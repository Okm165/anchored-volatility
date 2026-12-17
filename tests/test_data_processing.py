"""Pre-model data processing tests: calendar, Dataframely contracts, QA anomaly gates."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest
from vol_core.values import from_utc_ns, to_utc_ns
from vol_data.calendar import (
    NY_TZ,
    UTC,
    session_frame,
    session_schedule,
)
from vol_data.quality import (
    DataQualityError,
    audit_bars,
    audit_cboe,
    audit_news,
)
from vol_data.schemas import (
    AdjustedIntradayBarSchema,
    CboeVolSurfaceSchema,
    MarketDataCollection,
    PointInTimeNewsSchema,
)
from vol_features.panel_builder import build_volatility_panel

from tests.helpers import clean_synthetic

# ---------------------------------------------------------------------------
# Calendar / DST / half-days
# ---------------------------------------------------------------------------


def test_xnys_calendar_dst_decision_cutoff_and_half_days() -> None:
    sessions = session_schedule("2024-01-02", "2024-07-08")
    by_date = {s.session_date: s for s in sessions}
    winter = by_date[dt.date(2024, 1, 2)]
    summer = by_date[dt.date(2024, 7, 1)]
    # EST (-05:00) -> 14:25 UTC; EDT (-04:00) -> 13:25 UTC
    assert winter.tau_utc == dt.datetime(2024, 1, 2, 14, 25, tzinfo=UTC)
    assert summer.tau_utc == dt.datetime(2024, 7, 1, 13, 25, tzinfo=UTC)
    assert winter.open_utc == dt.datetime(2024, 1, 2, 14, 30, tzinfo=UTC)
    assert winter.close_utc == dt.datetime(2024, 1, 2, 21, 0, tzinfo=UTC)
    assert winter.expected_bars == 78
    # July 4 holiday absent, July 3 early close 13:00 ET = 17:00 UTC, 42 bars
    assert dt.date(2024, 7, 4) not in by_date
    half = by_date[dt.date(2024, 7, 3)]
    assert half.is_half_day is True
    assert half.expected_bars == 42
    assert half.close_utc == dt.datetime(2024, 7, 3, 17, 0, tzinfo=UTC)
    assert half.tau_utc.astimezone(NY_TZ).strftime("%H:%M") == "09:25"
    # Weekend gap: Friday July 5 -> Monday July 8 gap = 3 calendar days
    assert by_date[dt.date(2024, 7, 8)].gap_days == 3
    assert by_date[dt.date(2024, 7, 5)].gap_days == 2
    # Decision clock strictly before open on every session
    for s in sessions:
        assert s.tau_utc < s.open_utc < s.close_utc
        assert s.tau_utc.astimezone(NY_TZ).date() == s.session_date
    f = session_frame(sessions)
    assert f.height == len(sessions)
    assert f.schema["tau_utc"] == pl.Datetime("ns", "UTC")
    assert f.filter(pl.col("is_half_day")).height == 1
    assert to_utc_ns(dt.datetime(1970, 1, 1, tzinfo=UTC)) == 0
    assert from_utc_ns(winter.tau_utc_ns) == winter.tau_utc
    with pytest.raises(ValueError):
        session_schedule("2024-07-08", "2024-07-01")
    with pytest.raises(ValueError):
        to_utc_ns(dt.datetime(2024, 1, 2))  # naive datetime rejected


# ---------------------------------------------------------------------------
# Dataframely v3.1 runtime contracts
# ---------------------------------------------------------------------------


def test_dataframely_schemas_and_collection_contracts() -> None:
    ts0 = dt.datetime(2024, 7, 1, 13, 30, tzinfo=UTC)
    good_bars = pl.DataFrame(
        {
            "entity_id": ["VTI", "VTI"],
            "ts_utc": [ts0, ts0 + dt.timedelta(minutes=5)],
            "session_date": [dt.date(2024, 7, 1), dt.date(2024, 7, 1)],
            "open": [500.0, 500.5],
            "high": [501.0, 501.5],
            "low": [499.5, 500.0],
            "close": [500.5, 501.0],
            "volume": [1000, 2000],
        },
        schema_overrides={"ts_utc": pl.Datetime("ns", "UTC")},
    )
    assert AdjustedIntradayBarSchema.is_valid(good_bars)
    bad_env = good_bars.with_columns(pl.lit(498.0).alias("high"))
    assert not AdjustedIntradayBarSchema.is_valid(bad_env)
    bad_price = good_bars.with_columns(pl.lit(-1.0).alias("low"))
    assert not AdjustedIntradayBarSchema.is_valid(bad_price)
    bad_vol = good_bars.with_columns(pl.lit(-5).alias("volume"))
    assert not AdjustedIntradayBarSchema.is_valid(bad_vol)

    good_news = pl.DataFrame(
        {
            "article_id": ["a1"],
            "created_at_utc": [dt.datetime(2024, 7, 1, 12, 0, tzinfo=UTC)],
            "source": ["wire"],
            "headline": ["Markets steady ahead of data"],
            "summary": pl.Series([None], dtype=pl.String),
        },
        schema_overrides={"created_at_utc": pl.Datetime("ns", "UTC")},
    )
    assert PointInTimeNewsSchema.is_valid(good_news)
    midnight = good_news.with_columns(
        pl.lit(dt.datetime(2024, 7, 1, 0, 0, 0, tzinfo=UTC)).alias("created_at_utc")
    )
    assert not PointInTimeNewsSchema.is_valid(midnight)
    short = good_news.with_columns(pl.lit("ab").alias("headline"))
    assert not PointInTimeNewsSchema.is_valid(short)

    good_cboe = pl.DataFrame(
        {
            "session_date": [dt.date(2024, 7, 1)],
            "vix_close": [15.0],
            "vix3m_close": [16.0],
            "vvix_close": [80.0],
            "skew_close": [130.0],
        }
    )
    assert CboeVolSurfaceSchema.is_valid(good_cboe)
    assert not CboeVolSurfaceSchema.is_valid(good_cboe.with_columns(pl.lit(0.0).alias("vix_close")))

    assert MarketDataCollection.is_valid({"bars": good_bars.lazy(), "cboe": good_cboe.lazy()})
    # CBOE date with no corresponding bar coverage violates the multi-table contract.
    extra_cboe = pl.concat(
        [
            good_cboe,
            good_cboe.with_columns(pl.lit(dt.date(2024, 7, 2)).alias("session_date")),
        ]
    )
    assert not MarketDataCollection.is_valid({"bars": good_bars.lazy(), "cboe": extra_cboe.lazy()})


# ---------------------------------------------------------------------------
# audit_bars anomaly detection
# ---------------------------------------------------------------------------


def _small_clean():
    return clean_synthetic("2024-01-02", "2024-02-29", seed=7)


def test_audit_bars_clean_and_schema_rejections() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    raw = ds.bars
    # Corrupt one OHLC envelope and one negative price; both must be dropped & counted.
    bad = raw.clone()
    bad[10, "high"] = float(bad[10, "close"]) - 5.0
    bad[11, "low"] = -3.0
    clean, rep, quarantined = audit_bars(bad, sessions)
    assert clean.height == raw.height - 2
    assert quarantined.height == 2
    codes = {i.code: i for i in rep.issues}
    assert (
        "schema_invalid_bars_dropped" in codes and codes["schema_invalid_bars_dropped"].count == 2
    )
    assert not rep.has_errors
    assert AdjustedIntradayBarSchema.is_valid(
        clean.select(
            ["entity_id", "ts_utc", "session_date", "open", "high", "low", "close", "volume"]
        )
    )


def test_audit_bars_duplicates_conflicts_and_ordering() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    raw = ds.bars
    # Exact duplicate retry row
    dup = pl.concat([raw, raw.slice(100, 1)])
    clean, rep, _ = audit_bars(dup, sessions)
    assert clean.height == raw.height
    assert any(i.code == "duplicate_bars_dropped" and i.count == 1 for i in rep.issues)
    assert not rep.has_errors
    # Conflicting duplicate values must be a blocking error
    conflict_row = raw.slice(100, 1).with_columns(pl.col("close") * 1.01)
    conflict = pl.concat([raw, conflict_row])
    _clean2, rep2, _ = audit_bars(conflict, sessions)
    assert rep2.has_errors
    assert any(
        i.code == "conflicting_duplicate_bars" and i.severity == "error" for i in rep2.issues
    )
    # Out-of-order rows sorted deterministically
    shuffled = raw.sample(fraction=1.0, shuffle=True, seed=3)
    clean3, _rep3, _ = audit_bars(shuffled, sessions)
    assert clean3.get_column("ts_utc").is_sorted()
    assert clean3.height == raw.height


def test_audit_bars_extended_hours_and_misaligned_and_nonsession() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    raw = ds.bars
    first_session = sessions[0]
    row = raw.slice(0, 1)
    pre_market = row.with_columns(
        pl.lit(first_session.open_utc - dt.timedelta(minutes=30))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("ts_utc"),
        pl.lit(first_session.session_date).alias("session_date"),
    )
    after_close = row.with_columns(
        pl.lit(first_session.close_utc).cast(pl.Datetime("ns", "UTC")).alias("ts_utc"),
        pl.lit(first_session.session_date).alias("session_date"),
    )
    # Find a Saturday inside the range
    sat = first_session.session_date + dt.timedelta(
        days=(5 - first_session.session_date.weekday()) % 7 or 7
    )
    weekend = row.with_columns(
        pl.lit(dt.datetime.combine(sat, dt.time(14, 30, tzinfo=UTC)))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("ts_utc"),
        pl.lit(sat).alias("session_date"),
    )
    # Misaligned 5-minute bar timestamp at 13:32 UTC instead of 13:35
    mis = row.with_columns(
        pl.lit(dt.datetime(2024, 1, 2, 14, 33, 0, tzinfo=UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("ts_utc"),
        pl.lit(dt.date(2024, 1, 2)).alias("session_date"),
    )
    mixed = pl.concat([raw, pre_market, after_close, weekend, mis])
    clean, rep, _ = audit_bars(mixed, sessions)
    codes = {i.code for i in rep.issues}
    assert "extended_hours_bars_dropped" in codes
    assert "non_session_bars_dropped" in codes
    assert "misaligned_bar_timestamps" in codes
    assert clean.height <= raw.height + 0  # all injected anomalies removed
    # No pre/post bars remain
    assert not clean.filter(pl.col("bar_index") < 0).height
    assert not clean.filter(pl.col("ts_utc").dt.minute() % 5 != 0).height


def test_audit_bars_missing_bar_incomplete_session_and_half_day() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = clean_synthetic("2024-06-24", "2024-07-10", seed=5)
    raw = ds.bars
    target_day = dt.date(2024, 6, 26)
    sess = next(s for s in sessions if s.session_date == target_day)
    remove_ts = sess.open_utc + dt.timedelta(minutes=5 * 37)
    raw_bad = raw.filter(
        ~((pl.col("session_date") == target_day) & (pl.col("ts_utc") == remove_ts))
    )
    clean, rep, _ = audit_bars(raw_bad, sessions)
    incomplete = [i for i in rep.issues if i.code == "incomplete_sessions"]
    assert incomplete and incomplete[0].count == 1
    # July 3 early close: 42 bars complete, flagged half-day, not a validation error
    half_day = dt.date(2024, 7, 3)
    assert clean.filter(pl.col("session_date") == half_day).height == 42
    assert (
        bool(clean.filter(pl.col("session_date") == half_day).get_column("is_half_day")[0]) is True
    )
    assert any(i.code == "incomplete_sessions" for i in rep.issues)
    # Panel marks incomplete day target invalid and half-day non-eligible while memory continues
    news_c, _ = audit_news(ds.news, sessions, now_utc=dt.datetime(2026, 12, 15, tzinfo=UTC))
    cboe_c, _ = audit_cboe(ds.cboe, sessions)
    panel = build_volatility_panel(clean, news_c, cboe_c, session_frame(sessions))
    row_target = panel.filter(pl.col("session_date") == target_day).to_dicts()[0]
    assert row_target["session_complete"] is False
    assert row_target["target_valid"] is False
    assert row_target["model_eligible"] is False
    assert row_target["y_rv"] is None
    row_half = panel.filter(pl.col("session_date") == half_day).to_dicts()[0]
    assert row_half["session_complete"] is True
    assert row_half["is_half_day"] is True
    assert row_half["target_valid"] is False and row_half["model_eligible"] is False
    # Subsequent regular day is still model eligible and uses the prior valid memory
    next_day = panel.filter(pl.col("session_date") > half_day).sort("session_date").to_dicts()[0]
    assert next_day["model_eligible"] is True


def test_audit_bars_volume_parity_iex_fallback_and_extreme_move() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    # Simulate IEX-only (2% of consolidated volume) -> blocking error
    low_vol = ds.bars.with_columns((pl.col("volume") * 0.02).cast(pl.Int64).alias("volume"))
    _clean, rep, _ = audit_bars(low_vol, sessions)
    assert rep.has_errors
    assert any(
        i.code == "volume_parity_suspected_iex" and i.severity == "error" for i in rep.issues
    )
    with pytest.raises(DataQualityError):
        rep.assert_ok()
    # Extreme 5m return injection -> warning, not dropped
    raw = ds.bars.clone()
    idx = 5
    # Make bar 5 jump +40% while maintaining OHLC envelope
    old_open = float(raw[idx, "open"])
    new_close = old_open * 1.40
    raw[idx, "close"] = new_close
    raw[idx, "high"] = new_close * 1.001
    raw[idx + 1, "open"] = new_close
    raw[idx + 1, "high"] = max(float(raw[idx + 1, "high"]), new_close)
    raw[idx + 1, "low"] = min(float(raw[idx + 1, "low"]), new_close)
    _clean2, rep2, _ = audit_bars(raw, sessions)
    ext = [i for i in rep2.issues if i.code == "extreme_5m_returns"]
    assert ext and ext[0].severity == "warning" and ext[0].count >= 1


def test_audit_bars_empty_wrong_dtype_entity() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    empty = ds.bars.head(0)
    _c, rep, _ = audit_bars(empty, sessions)
    assert rep.has_errors and any(i.code == "empty_bars" for i in rep.issues)
    naive = ds.bars.with_columns(pl.col("ts_utc").dt.replace_time_zone(None))
    _c, rep2, _ = audit_bars(naive, sessions)
    assert any(i.code == "ts_not_utc_ns" and i.severity == "error" for i in rep2.issues)
    other = ds.bars.with_columns(pl.lit("QQQ").alias("entity_id"))
    _c, rep3, _ = audit_bars(other, sessions)
    assert any(i.code == "unexpected_entity" and i.severity == "error" for i in rep3.issues)
    missing = ds.bars.drop("close")
    _c, rep4, _ = audit_bars(missing, sessions)
    assert any(i.code == "missing_columns" and i.severity == "error" for i in rep4.issues)


# ---------------------------------------------------------------------------
# audit_news anomaly detection
# ---------------------------------------------------------------------------


def test_audit_news_midnight_future_duplicates_and_schema() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    raw = ds.news
    now = dt.datetime(2026, 12, 15, tzinfo=UTC)
    base = raw.slice(0, 3)
    midnight = base.slice(0, 1).with_columns(
        pl.lit("midnight-bad").alias("article_id"),
        pl.lit(dt.datetime(2024, 1, 5, 0, 0, 0, tzinfo=UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("created_at_utc"),
    )
    future = base.slice(0, 1).with_columns(
        pl.lit("future-bad").alias("article_id"),
        pl.lit(dt.datetime(2027, 1, 1, 12, 0, tzinfo=UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("created_at_utc"),
    )
    # Same article_id with a later timestamp (keep earliest)
    dup_existing = raw.slice(0, 1)
    dup_later = dup_existing.with_columns(
        (pl.col("created_at_utc") + pl.duration(hours=2)).alias("created_at_utc"),
        pl.lit("later edit headline").alias("headline"),
    )
    short = base.slice(0, 1).with_columns(
        pl.lit("short-bad").alias("article_id"), pl.lit("ab").alias("headline")
    )
    null_ts = base.slice(0, 1).with_columns(
        pl.lit("null-bad").alias("article_id"),
        pl.lit(None).cast(pl.Datetime("ns", "UTC")).alias("created_at_utc"),
    )
    parts = [raw, midnight, future, dup_later, short, null_ts]
    parts = [p.with_columns(pl.col("created_at_utc").cast(pl.Datetime("ns", "UTC"))) for p in parts]
    injected = pl.concat(parts)
    clean, rep = audit_news(injected, sessions, now_utc=now)
    codes = {i.code: i for i in rep.issues}
    assert "midnight_truncated_timestamps_dropped" in codes
    assert "future_news_timestamps" in codes and codes["future_news_timestamps"].severity == "error"
    assert codes["duplicate_article_ids_dropped"].count >= 1
    assert "schema_invalid_news_dropped" in codes
    assert not clean.filter(pl.col("article_id") == "midnight-bad").height
    assert not clean.filter(pl.col("article_id") == "future-bad").height
    assert not clean.filter(pl.col("article_id") == "short-bad").height
    # Earliest duplicate kept (not the later edited headline)
    kept = clean.filter(pl.col("article_id") == dup_existing["article_id"][0]).to_dicts()[0]
    assert kept["headline"] == dup_existing["headline"][0]
    assert not clean.filter(
        (pl.col("created_at_utc").dt.hour() == 0)
        & (pl.col("created_at_utc").dt.minute() == 0)
        & (pl.col("created_at_utc").dt.second() == 0)
    ).height
    assert rep.has_errors  # future timestamp is blocking
    assert PointInTimeNewsSchema.is_valid(clean)

    # A corrupt-timestamp duplicate must not shadow a valid copy of the same
    # article_id during deduplication (invalid rows are dropped before dedup).
    good = raw.slice(0, 1).with_columns(
        pl.lit("shadow-test").alias("article_id"),
        pl.lit(dt.datetime(2024, 1, 5, 12, 30, tzinfo=UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("created_at_utc"),
        pl.lit("Valid duplicate headline").alias("headline"),
    )
    bad_midnight = good.with_columns(
        pl.lit(dt.datetime(2024, 1, 5, 0, 0, 0, tzinfo=UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("created_at_utc"),
        pl.lit("Corrupt midnight headline").alias("headline"),
    )
    for order in (pl.concat([bad_midnight, good]), pl.concat([good, bad_midnight])):
        kept_clean, kept_rep = audit_news(order, sessions, now_utc=now)
        rows = kept_clean.filter(pl.col("article_id") == "shadow-test").to_dicts()
        assert len(rows) == 1
        assert rows[0]["headline"] == "Valid duplicate headline"
        assert rows[0]["created_at_utc"] == dt.datetime(2024, 1, 5, 12, 30, tzinfo=UTC)
        assert not kept_rep.has_errors


def test_audit_news_boundary_stats_and_empty() -> None:
    _ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    tau0 = sessions[0].tau_utc
    exact = pl.DataFrame(
        {
            "article_id": ["exact-cutoff"],
            "created_at_utc": [tau0],
            "source": ["wire"],
            "headline": ["Exact cutoff headline"],
            "summary": [""],
        },
        schema_overrides={"created_at_utc": pl.Datetime("ns", "UTC")},
    )
    only = exact
    clean, rep = audit_news(only, sessions, now_utc=dt.datetime(2026, 12, 15, tzinfo=UTC))
    assert clean.height == 1
    assert clean["summary"][0] is None  # blank summary normalized to null
    assert rep.stats["n_on_exact_cutoff_boundary"] == 1
    # Exact cutoff is not known at tau0; it is assigned to the next decision session.
    assert rep.stats["n_decision_sessions_zero_new_news"] == len(sessions) - 1
    empty = _news.head(0)
    clean_e, rep_e = audit_news(empty, sessions, now_utc=dt.datetime(2026, 12, 15, tzinfo=UTC))
    assert clean_e.height == 0
    assert any(i.code == "empty_news" for i in rep_e.issues)
    assert not rep_e.has_errors


# ---------------------------------------------------------------------------
# audit_cboe anomaly gates
# ---------------------------------------------------------------------------


def test_audit_cboe_anomalies() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    raw = ds.cboe
    clean, rep = audit_cboe(raw, sessions)
    assert not rep.has_errors and clean.height == raw.height
    # Duplicate date + invalid negative + missing session + non-session date + extreme level
    missing_day = raw.get_column("session_date")[5]
    extreme_day = raw.get_column("session_date")[2]
    dup = raw.slice(0, 1)
    invalid = raw.slice(1, 1).with_columns(
        pl.lit(dt.date(1999, 1, 1)).alias("session_date"), pl.lit(-1.0).alias("vix_close")
    )
    non_session = raw.slice(0, 1).with_columns(
        pl.lit(dt.date(2024, 1, 6)).alias("session_date")
    )  # Saturday
    base = raw.with_columns(
        pl.when(pl.col("session_date") == extreme_day)
        .then(150.0)
        .otherwise(pl.col("vix_close"))
        .alias("vix_close")
    ).filter(pl.col("session_date") != missing_day)
    bad = pl.concat([base, dup, invalid, non_session])
    clean2, rep2 = audit_cboe(bad, sessions)
    codes = {i.code for i in rep2.issues}
    assert "duplicate_cboe_dates_dropped" in codes
    assert "schema_invalid_cboe_dropped" in codes
    assert "cboe_missing_sessions" in codes
    assert "cboe_non_session_dates_dropped" in codes
    assert "cboe_extreme_levels" in codes
    assert clean2.filter(pl.col("session_date") == missing_day).height == 0
    assert not clean2.filter(pl.col("session_date") == dt.date(2024, 1, 6)).height
    # No forward filling: missing session stays absent
    assert (
        clean2.height == raw.height - 1
    )  # only missing_day removed; duplicate/invalid/Saturday dropped from injected additions
    empty, rep_e = audit_cboe(ds.cboe.head(0), sessions)
    assert empty.height == 0 and rep_e.has_errors
    assert CboeVolSurfaceSchema.is_valid(clean2)


# ---------------------------------------------------------------------------
# Additional pre-model anomaly gates (future bars, split artifacts, stale CBOE, conflicts)
# ---------------------------------------------------------------------------


def test_audit_bars_future_timestamps_split_gap_and_zero_range() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    now = dt.datetime(2026, 12, 15, tzinfo=UTC)
    future_row = ds.bars.slice(0, 1).with_columns(
        pl.lit(dt.datetime(2099, 1, 2, 14, 30, tzinfo=UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("ts_utc"),
        pl.lit(dt.date(2099, 1, 2)).alias("session_date"),
    )
    with_future = pl.concat([ds.bars, future_row])
    clean, rep, quarantined = audit_bars(with_future, sessions, now_utc=now)
    codes = {i.code: i for i in rep.issues}
    assert "future_bar_timestamps" in codes and codes["future_bar_timestamps"].severity == "error"
    assert clean.height == ds.bars.height
    assert quarantined.filter(pl.col("ts_utc").dt.year() == 2099).height == 1

    # Split-like multiplicative gap: scale all prices from a mid-range session onward by 2.1x.
    pivot = sessions[10].session_date
    split_bars = ds.bars.with_columns(
        [
            pl.when(pl.col("session_date") >= pivot)
            .then(pl.col(c) * 2.1)
            .otherwise(pl.col(c))
            .alias(c)
            for c in ("open", "high", "low", "close")
        ]
    )
    _c2, rep2, _q2 = audit_bars(split_bars, sessions)
    split_issue = next(i for i in rep2.issues if i.code == "suspected_unadjusted_split")
    assert split_issue.severity == "error" and split_issue.count >= 1
    assert rep2.has_errors

    # Zero-range bars signal stale/flat fills (warning, not dropped).
    raw = ds.bars.clone()
    row = raw.slice(50, 1)
    px = float(row["close"][0])
    flat = row.with_columns(
        [
            pl.lit(px).alias("open"),
            pl.lit(px).alias("high"),
            pl.lit(px).alias("low"),
            pl.lit(px).alias("close"),
        ]
    )
    zero_range = pl.concat([raw.slice(0, 50), flat, raw.slice(51)])
    _c3, rep3, _q3 = audit_bars(zero_range, sessions)
    assert any(i.code == "zero_range_bars" and i.severity == "warning" for i in rep3.issues)
    assert not rep3.has_errors


def test_audit_news_conflicting_duplicates_and_boundary_warning() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    raw = ds.news.slice(0, 5)
    first = raw.slice(0, 1)
    edited = first.with_columns(pl.lit("Edited later headline version").alias("headline"))
    injected = pl.concat([raw, edited])
    clean, rep = audit_news(injected, sessions, now_utc=dt.datetime(2026, 12, 15, tzinfo=UTC))
    codes = {i.code for i in rep.issues}
    assert "duplicate_article_ids_dropped" in codes
    assert "conflicting_duplicate_article_ids" in codes
    assert clean.height == raw.height
    # Exact cutoff timestamp is flagged as a warning (strict inequality excludes it)
    tau0 = sessions[0].tau_utc
    exact = pl.DataFrame(
        {
            "article_id": ["exact-cutoff-warning"],
            "created_at_utc": [tau0],
            "source": ["wire"],
            "headline": ["Exact cutoff warning headline"],
            "summary": [None],
        },
        schema_overrides={"created_at_utc": pl.Datetime("ns", "UTC")},
    )
    _clean_e, rep_e = audit_news(exact, sessions, now_utc=dt.datetime(2026, 12, 15, tzinfo=UTC))
    assert any(
        i.code == "news_on_exact_cutoff_boundary" and i.severity == "warning" for i in rep_e.issues
    )


def test_audit_cboe_flat_series_warning() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = _small_clean()
    dates = ds.cboe.get_column("session_date").to_list()
    flat_val = float(ds.cboe.get_column("vix_close")[0])
    flat = ds.cboe.with_columns(
        pl.when(pl.col("session_date").is_in(dates[:6]))
        .then(pl.lit(flat_val))
        .otherwise(pl.col("vix_close"))
        .alias("vix_close")
    )
    clean, rep = audit_cboe(flat, sessions)
    assert any(i.code == "cboe_flat_series" and i.severity == "warning" for i in rep.issues)
    assert rep.stats["max_consecutive_flat_vix"] >= 6
    assert clean.height == ds.cboe.height


def test_synthetic_generator_rejects_invalid_article_budget() -> None:
    from vol_data.synthetic import generate_synthetic_dataset

    with pytest.raises(ValueError, match="max_articles_per_day"):
        generate_synthetic_dataset("2024-01-02", "2024-01-05", max_articles_per_day=1)


def test_audit_bars_and_cboe_block_unusable_frames() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = clean_synthetic("2024-01-02", "2024-02-29", seed=7)
    # Drop one bar from every session -> no complete session remains -> blocking error.
    first_only = sessions[0]
    one_day = ds.bars.filter(pl.col("session_date") == first_only.session_date).sort("ts_utc")
    missing_one = pl.concat([one_day.head(77), one_day.tail(0)])
    _clean, rep, _q = audit_bars(missing_one, [first_only])
    assert rep.has_errors
    assert any(i.code == "no_complete_sessions" and i.severity == "error" for i in rep.issues)

    # Corrupt >5% of OHLC envelopes -> blocking excessive-drop error (not just warning).
    bad = ds.bars.clone()
    n_corrupt = max(20, int(bad.height * 0.10))
    bad = bad.with_columns(
        pl.when(pl.int_range(pl.len()) < n_corrupt)
        .then(pl.col("high") * 0.5)
        .otherwise(pl.col("high"))
        .alias("high")
    )
    _clean2, rep2, _q2 = audit_bars(bad, sessions)
    assert rep2.has_errors
    assert any(i.code == "excessive_schema_invalid_bars" for i in rep2.issues)

    # All CBOE rows invalid -> error rather than silently returning an empty surface.
    all_bad_cboe = ds.cboe.with_columns(pl.lit(-1.0).alias("vix_close"))
    clean_c, rep_c = audit_cboe(all_bad_cboe, sessions)
    assert clean_c.height == 0 and rep_c.has_errors
    assert any(i.code == "no_valid_cboe_rows" and i.severity == "error" for i in rep_c.issues)


def test_build_panel_requires_columns_even_for_empty_frames() -> None:
    _ds, bars, _news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    import pytest as _pytest

    with _pytest.raises(ValueError, match="news frame missing columns"):
        build_volatility_panel(bars, pl.DataFrame(), cboe, sf)
    with _pytest.raises(ValueError, match="bars frame missing columns"):
        build_volatility_panel(pl.DataFrame(), pl.DataFrame(), cboe, sf)


def test_audit_bars_nanosecond_grid_misalignment_and_excessive_incomplete_sessions() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    raw = ds.bars
    row = raw.slice(40, 1).with_columns(
        (pl.col("ts_utc").dt.timestamp("ns") + 1).cast(pl.Datetime("ns", "UTC")).alias("ts_utc")
    )
    bad = pl.concat([raw, row])
    clean, rep, _q = audit_bars(bad, sessions)
    assert any(
        i.code == "misaligned_bar_timestamps" and i.severity == "warning" for i in rep.issues
    )
    assert clean.filter(pl.col("ts_utc").dt.nanosecond() != 0).height == 0

    # Drop one bar from >20% of sessions -> blocking excessive_incomplete_sessions error.
    session_dates = raw.get_column("session_date").unique().sort().to_list()
    n_corrupt = max(3, int(len(session_dates) * 0.25))
    corrupt_dates = session_dates[:n_corrupt]
    # Remove one interior bar from each selected session
    to_drop = (
        raw.filter(pl.col("session_date").is_in(corrupt_dates))
        .group_by("session_date")
        .agg(pl.col("ts_utc").sort().slice(35, 1).alias("drop_ts"))
    )
    drop_keys = {(r["session_date"], r["drop_ts"][0]) for r in to_drop.to_dicts()}
    import polars as _pl

    drop_df = _pl.DataFrame(
        [{"session_date": k[0], "ts_utc": k[1]} for k in sorted(drop_keys)],
        schema={"session_date": _pl.Date, "ts_utc": _pl.Datetime("ns", "UTC")},
    )
    partial = raw.join(drop_df, on=["session_date", "ts_utc"], how="anti")
    _clean2, rep2, _q2 = audit_bars(partial, sessions)
    assert rep2.has_errors
    assert any(
        i.code == "excessive_incomplete_sessions" and i.severity == "error" for i in rep2.issues
    )


def test_audit_news_all_invalid_and_cboe_excessive_missing_sessions() -> None:
    ds, _bars, _news, _cboe, sessions, _sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    now = dt.datetime(2026, 12, 15, tzinfo=UTC)
    # Non-empty news input where every row violates schema -> blocking error
    all_bad = ds.news.head(5).with_columns(pl.lit("ab").alias("headline"))
    clean, rep = audit_news(all_bad, sessions, now_utc=now)
    assert clean.height == 0 and rep.has_errors
    assert any(i.code == "no_valid_news_rows" and i.severity == "error" for i in rep.issues)

    # Dropping >20% of CBOE sessions inside the covered date range -> blocking error
    n_drop = max(3, int(ds.cboe.height * 0.30))
    ordered = ds.cboe.sort("session_date").with_row_index("_row")
    keep = ordered.filter(~((pl.col("_row") >= 5) & (pl.col("_row") < 5 + n_drop))).drop("_row")
    clean_c, rep_c = audit_cboe(keep, sessions)
    assert rep_c.has_errors
    assert any(
        i.code == "excessive_missing_cboe_sessions" and i.severity == "error" for i in rep_c.issues
    )
    assert clean_c.height == keep.height


def test_quality_gates_reject_malformed_column_dtypes_without_crashing() -> None:
    _ds, bars, news, cboe, sessions, _sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    clean_b, rep_b, _ = audit_bars(bars.with_columns(pl.col("open").cast(pl.String)), sessions)
    assert clean_b.height == 0 and rep_b.has_errors
    assert any(i.code == "bars_invalid_dtypes" for i in rep_b.errors)

    # Numeric non-float / integer widths are safely normalized before schema filtering.
    cast_b, rep_cast, _ = audit_bars(
        bars.with_columns([pl.col(c).cast(pl.Float32) for c in ("open", "high", "low", "close")]),
        sessions,
    )
    assert not rep_cast.has_errors and cast_b.height == bars.height

    clean_n, rep_n = audit_news(news.with_columns(pl.lit(123).alias("article_id")), sessions)
    assert clean_n.height == 0 and rep_n.has_errors
    assert any(i.code == "news_invalid_dtypes" for i in rep_n.errors)

    clean_c, rep_c = audit_cboe(cboe.with_columns(pl.col("vix_close").cast(pl.String)), sessions)
    assert clean_c.height == 0 and rep_c.has_errors
    assert any(i.code == "cboe_invalid_dtypes" for i in rep_c.errors)

    # All-null nullable CBOE column is cast cleanly instead of crashing Dataframely.
    clean_null, rep_null = audit_cboe(cboe.with_columns(pl.lit(None).alias("vvix_close")), sessions)
    assert not rep_null.has_errors and clean_null.height == cboe.height


def test_audit_cboe_flags_head_and_tail_required_coverage_gaps() -> None:
    _ds, _bars, _news, cboe, sessions, _sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    ordered = cboe.sort("session_date")
    n = ordered.height

    # Missing leading sessions (before CBOE coverage starts) are required lags too.
    drop_head = ordered.tail(n - max(2, int(n * 0.3)))
    _clean_head, rep_head = audit_cboe(drop_head, sessions)
    assert rep_head.has_errors
    assert any(
        i.code == "excessive_missing_cboe_sessions" and i.severity == "error"
        for i in rep_head.issues
    )
    assert rep_head.stats["missing_session_count"] > 0

    # Missing trailing required sessions must not be hidden by min/max bounds.
    drop_tail = ordered.head(n - max(2, int(n * 0.3)))
    _clean_tail, rep_tail = audit_cboe(drop_tail, sessions)
    assert rep_tail.has_errors
    assert any(i.code == "cboe_missing_sessions" for i in rep_tail.issues)
    assert rep_tail.stats["missing_session_count"] > 0

    # The final panel session's own CBOE row is not a required t-1 lag.
    without_last = ordered.head(n - 1)
    _clean_last, rep_last = audit_cboe(without_last, sessions)
    assert rep_last.stats["missing_session_count"] == 0
    assert not rep_last.has_errors
