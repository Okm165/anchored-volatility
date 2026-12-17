"""Gold panel causal contract, group symmetries, causal proof and pre-model audit."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
from vol_data.quality import audit_bars
from vol_eval.audits import audit_gold_panel
from vol_eval.causality_gate import DECISION_FEATURE_COLUMNS, assert_causal_prefix_invariance
from vol_features.cboe_surface import cboe_frame_to_surface_book
from vol_features.news_features import (
    build_news_index,
    compute_news_features,
)
from vol_features.panel_builder import build_volatility_panel, build_volatility_panel_from_surface
from vol_features.panel_schema import (
    M0_FEATURES,
    M3_FEATURES,
    PANEL_DECISION_COLUMNS,
    PANEL_FINITE_FLOAT_COLUMNS,
    PANEL_NON_NULL_COLUMNS,
    PANEL_OUTCOME_COLUMNS,
    PANEL_SCHEMA,
    PanelConfig,
)

from tests.helpers import (
    clean_synthetic,
    synthetic_panel,
)


def test_panel_schema_categories_partition_columns() -> None:
    all_cols = set(PANEL_SCHEMA)
    decision = set(PANEL_DECISION_COLUMNS)
    outcome = set(PANEL_OUTCOME_COLUMNS)
    assert decision | outcome == all_cols
    assert not (decision & outcome)
    assert DECISION_FEATURE_COLUMNS == PANEL_DECISION_COLUMNS
    assert set(PANEL_NON_NULL_COLUMNS) <= all_cols
    assert set(PANEL_FINITE_FLOAT_COLUMNS) <= set(PANEL_NON_NULL_COLUMNS)
    assert tuple(c for c in PANEL_SCHEMA if c in decision) == PANEL_DECISION_COLUMNS


def test_canonical_json_strictness_and_json_safe_sanitization() -> None:
    from vol_core.values import canonical_json as canonical_json_fn
    from vol_core.values import json_safe as json_safe_fn

    assert json_safe_fn({"x": float("nan"), "y": [np.inf, -np.inf]}) == {
        "x": None,
        "y": [None, None],
    }
    assert canonical_json_fn({"a": 1, "b": [1.5, None]}) == '{"a":1,"b":[1.5,null]}'
    assert canonical_json_fn({3, 1, 2}) == "[1,2,3]"
    for bad in (float("nan"), float("inf"), {"nested": [float("nan")]}):
        with pytest.raises(ValueError, match="Non-finite"):
            canonical_json_fn(bad)


def test_clean_synthetic_panel_contract_and_identity() -> None:
    panel, sessions, _sf = synthetic_panel("2024-01-02", "2024-07-10", seed=7)
    assert panel.height == len(sessions)
    elig = panel.filter(pl.col("model_eligible"))
    assert elig.height > 100
    assert panel.to_dicts()[0]["has_prior_state"] is False
    assert panel.to_dicts()[0]["model_eligible"] is False
    comp = panel.filter(pl.col("session_complete"))
    diff_val = (
        (comp.get_column("c_cont") + comp.get_column("j_jump") - comp.get_column("rv")).abs().max()
    )
    assert isinstance(diff_val, (int, float))
    assert float(diff_val) < 1e-18
    assert (comp.get_column("c_cont") >= 0).all() and (comp.get_column("j_jump") >= 0).all()
    jump_share = comp.select((pl.col("j_jump") > 0).mean()).item()
    assert isinstance(jump_share, (int, float))
    assert float(jump_share) > 0.0
    half = panel.filter(pl.col("is_half_day"))
    assert half.height >= 1
    assert half.filter(pl.col("model_eligible") | pl.col("target_valid")).height == 0
    assert set(half.get_column("expected_bars").to_list()) == {42}
    assert (elig.get_column("y_rv") > 0).all()
    for c in M3_FEATURES:
        assert elig.select(pl.col(c).is_null() | ~pl.col(c).is_finite()).to_series().sum() == 0
    assert panel.get_column("session_date").is_sorted()
    assert not panel.select("session_date").is_duplicated().any()
    assert (
        panel.filter(pl.col("session_date") == dt.date(2024, 7, 8)).get_column("gap_days")[0] == 3
    )
    assert (len(M0_FEATURES), len(M3_FEATURES)) == (8, 8)


def test_cboe_lag_is_strictly_t_minus_one() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-01-31", seed=7)
    panel = build_volatility_panel(bars, news, cboe, sf)
    cboe_map = {r["session_date"]: r for r in cboe.to_dicts()}
    rows = panel.to_dicts()
    for i in range(1, len(rows)):
        row = rows[i]
        prev_date = rows[i - 1]["session_date"]
        expected_vix = cboe_map[prev_date]["vix_close"]
        assert math.isclose(row["vix_lag1"], expected_vix, rel_tol=1e-12)
        assert math.isclose(row["ln_vix_var"], math.log(expected_vix**2 / 252.0), rel_tol=1e-12)
        expected_slope = math.log(cboe_map[prev_date]["vix3m_close"] / expected_vix)
        assert math.isclose(row["vix_term_slope"], expected_slope, rel_tol=1e-12)
        assert row["vix_lag1"] != cboe_map[row["session_date"]]["vix_close"]


def test_news_cutoff_strictness_tier1_window_and_cap() -> None:
    _ds, bars, _news, cboe, sessions, sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    s1, s2, s3 = sessions[1], sessions[2], sessions[3]
    tau1, tau3 = s1.tau_utc, s3.tau_utc
    rows = [
        ("before", tau1 - dt.timedelta(minutes=5), "before cutoff headline"),
        ("exact", tau1, "exact cutoff boundary headline"),
        ("after", tau1 + dt.timedelta(minutes=5), "after cutoff headline"),
        ("old", tau3 - dt.timedelta(hours=25), "stale older than window headline"),
    ]
    crafted = pl.DataFrame(
        {
            "article_id": [r[0] for r in rows],
            "created_at_utc": [r[1] for r in rows],
            "source": ["wire"] * len(rows),
            "headline": [r[2] for r in rows],
            "summary": [None] * len(rows),
        },
        schema_overrides={"created_at_utc": pl.Datetime("ns", "UTC")},
    ).sort("created_at_utc")
    panel = build_volatility_panel(bars, crafted, cboe, sf)
    r1 = panel.filter(pl.col("session_date") == s1.session_date).to_dicts()[0]
    r2 = panel.filter(pl.col("session_date") == s2.session_date).to_dicts()[0]
    r3 = panel.filter(pl.col("session_date") == s3.session_date).to_dicts()[0]
    assert r1["n_news_bucket"] == 1
    assert r2["n_news_bucket"] == 3  # exact + after from s1, old from s3 bucket
    assert r3["n_news_bucket"] == 0
    assert r1["news_texts"] == ["before cutoff headline"]

    # Cap + up to 64 most recent headlines (oldest->newest) with supplied probabilities.
    s_cap = sessions[5]
    cap_rows: list[tuple[str, dt.datetime, str]] = []
    for j in range(80):
        ts = s_cap.tau_utc - dt.timedelta(minutes=1 + j)  # j=0 newest, j=79 oldest
        cap_rows.append((f"c{j}", ts, f"Headline item {j} deterministic headline"))
    cap_df = pl.DataFrame(
        {
            "article_id": [r[0] for r in cap_rows],
            "created_at_utc": [r[1] for r in cap_rows],
            "source": ["wire"] * len(cap_rows),
            "headline": [r[2] for r in cap_rows],
            "summary": [None] * len(cap_rows),
        },
        schema_overrides={"created_at_utc": pl.Datetime("ns", "UTC")},
    )
    panel_cap = build_volatility_panel(
        bars, cap_df, cboe, sf, max_headlines=64
    )
    row_cap = panel_cap.filter(pl.col("session_date") == s_cap.session_date).to_dicts()[0]
    assert len(row_cap["news_texts"]) == 64
    ids = [t.split()[2] for t in row_cap["news_texts"]]
    assert ids == [str(j) for j in range(63, -1, -1)]
    assert row_cap["news_dt_hours"] == sorted(row_cap["news_dt_hours"], reverse=True)
    cap_audit = audit_gold_panel(panel_cap, bars=bars, news=cap_df, cboe=cboe)
    cap_codes = {i["code"] for i in cap_audit["issues"]}
    assert "tier1_texts_mismatch" not in cap_codes
    assert "tier1_dt_mismatch" not in cap_codes


def test_news_buckets_join_asof_match_strict_prefix_buckets() -> None:
    base = 1_700_000_000_000_000_000
    taus = np.asarray([base, base + 1_000, base + 5_000], dtype=np.int64)
    created = [base - 10, base, base, base + 999, base + 1_000, base + 5_000]
    news = pl.DataFrame(
        {
            "article_id": [f"a{i}" for i in range(len(created))],
            "headline": [f"headline {i}" for i in range(len(created))],
            "summary": [None] * len(created),
        }
    ).with_columns(
        pl.Series("created_at_utc", created, dtype=pl.Int64).cast(pl.Datetime("ns", "UTC"))
    )
    index = build_news_index(news, taus, len(taus))
    assigned = np.searchsorted(taus, np.asarray(created, dtype=np.int64), side="right")
    expected: list[list[int]] = [[] for _ in taus]
    for j, sess_idx in enumerate(assigned):
        if 0 <= int(sess_idx) < len(taus):
            expected[int(sess_idx)].append(j)
    assert index.buckets == expected == [[0], [1, 2, 3], [4]]
    assert index.texts[index.buckets[0][0]] == "headline 0"
    with pytest.raises(ValueError, match="strictly increasing"):
        build_news_index(news, np.asarray([base, base], dtype=np.int64), 2)


def test_news_feature_consistency_and_quiet_day_masking() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-03-28", seed=9)
    panel = build_volatility_panel(bars, news, cboe, sf)
    rows = panel.to_dicts()
    for r in rows:
        assert r["has_news"] == (1.0 if r["n_news_bucket"] > 0 else 0.0)
        assert len(r["news_texts"]) == len(r["news_dt_hours"])
        if not r["n_news_bucket"]:
            assert r["has_news"] == 0.0
            assert r["news_texts"] == []
            assert r["news_dt_hours"] == []
    assert any(r["has_news"] == 1.0 for r in rows)
    assert any(r["has_news"] == 0.0 for r in rows)
    for r in rows:
        assert len(r["news_texts"]) <= 64
        for h in r["news_dt_hours"]:
            assert 0.0 < h <= 24.0 + 1e-9


def test_gold_panel_price_scaling_group_symmetry() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    panel_a = build_volatility_panel(bars, news, cboe, sf)
    lam = 7.3
    bars_scaled = bars.with_columns(
        [(pl.col(c) * lam).alias(c) for c in ("open", "high", "low", "close")]
    )
    panel_b = build_volatility_panel(
        bars_scaled, news, cboe, sf
    )
    exclude = {
        "session_date",
        "open_utc",
        "close_utc",
        "tau_utc",
        "tau_utc_ns",
        "is_half_day",
        "expected_bars",
        "gap_days",
        "prior_memory_days",
        "has_prior_state",
        "feature_valid",
        "news_texts",
        "news_dt_hours",
    }
    for c in DECISION_FEATURE_COLUMNS:
        if c in exclude:
            continue
        a = panel_a.get_column(c).to_numpy().astype(float)
        b = panel_b.get_column(c).to_numpy().astype(float)
        mask = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[mask], b[mask], rtol=1e-11, atol=1e-13), c
    y = panel_a.get_column("y_rv").to_numpy().astype(float)
    yb = panel_b.get_column("y_rv").to_numpy().astype(float)
    assert np.allclose(y, yb, rtol=1e-12, atol=0.0)


def test_causal_prefix_invariance_passes_and_leak_fails() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    pivots = [dt.date(2024, 2, 1), dt.date(2024, 2, 15)]
    report = assert_causal_prefix_invariance(
        bars,
        news,
        cboe,
        sf,
        pivots=pivots,
        builder_kwargs={"max_headlines": 8},
    )
    assert report["passed"] is True
    assert report["n_pivots"] == 2

    def leaky_builder(
        b: pl.DataFrame, n: pl.DataFrame, c: pl.DataFrame, s: pl.DataFrame, **kwargs: object
    ) -> pl.DataFrame:
        base = build_volatility_panel(b, n, c, s)
        future_max = float(cast("Any", b.get_column("close").max()))
        return base.with_columns(pl.lit(future_max).alias("z_f"))

    leak = assert_causal_prefix_invariance(
        bars,
        news,
        cboe,
        sf,
        pivots=pivots[:1],
        builder=leaky_builder,
        raise_on_fail=False,
    )
    assert leak["passed"] is False
    assert any(m.get("column") == "z_f" for m in leak["pivots"][0]["mismatches"])

    with pytest.raises(ValueError, match="max_headlines"):
        assert_causal_prefix_invariance(
            bars,
            news,
            cboe,
            sf,
            pivots=pivots[:1],
            builder_kwargs={"max_headlines": 0},
        )


def test_panel_memory_alignment_skips_first_and_post_gap_days() -> None:
    _ds, bars, news, cboe, sessions, sf = clean_synthetic("2024-06-24", "2024-07-10", seed=5)
    panel = build_volatility_panel(bars, news, cboe, sf)
    rows = panel.to_dicts()
    assert rows[0]["has_prior_state"] is False and rows[0]["model_eligible"] is False
    assert rows[1]["has_prior_state"] is False and rows[1]["model_eligible"] is False
    assert rows[2]["has_prior_state"] is True and rows[2]["prior_memory_days"] == 1
    assert rows[2]["model_eligible"] is True
    target_day = dt.date(2024, 6, 26)
    sess = next(s for s in sessions if s.session_date == target_day)
    remove_ts = sess.open_utc + dt.timedelta(minutes=5 * 10)
    raw_bad = bars.filter(
        ~((pl.col("session_date") == target_day) & (pl.col("ts_utc") == remove_ts))
    )
    clean, _rep, _q = audit_bars(raw_bad, sessions)
    panel2 = build_volatility_panel(clean, news, cboe, sf)
    r2 = {r["session_date"]: r for r in panel2.to_dicts()}
    next_day, day_after, follow = (
        dt.date(2024, 6, 27),
        dt.date(2024, 6, 28),
        dt.date(2024, 7, 1),
    )
    assert r2[target_day]["session_complete"] is False
    assert r2[target_day]["target_valid"] is False and r2[target_day]["y_rv"] is None
    assert r2[next_day]["daily_return"] is None
    assert r2[next_day]["prior_memory_days"] == 1
    assert r2[day_after]["daily_return"] is not None
    assert r2[day_after]["prior_memory_days"] == 1
    base_c = r2[target_day]["c_f_mean"]
    assert r2[next_day]["c_f_mean"] == base_c
    assert r2[day_after]["c_f_mean"] == base_c
    assert r2[follow]["prior_memory_days"] == 2
    assert r2[follow]["c_f_mean"] != base_c
    assert r2[next_day]["model_eligible"] is True


def test_audit_gold_panel_raw_news_and_formula_crosschecks() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    panel = build_volatility_panel(bars, news, cboe, sf)
    clean = audit_gold_panel(panel, bars=bars, news=news, cboe=cboe)
    assert clean["passed"] is True, clean["issues"]
    assert not [i for i in clean["issues"] if i["severity"] == "error"]

    row_date = panel.filter(pl.col("has_news") == 1.0).get_column("session_date")[0]
    bad_texts = panel.with_columns(
        pl.when(pl.col("session_date") == row_date)
        .then(
            pl.col("news_texts").list.eval(
                pl.when(pl.int_range(pl.len()) == 0)
                .then(pl.lit("tampered headline"))
                .otherwise(pl.element())
            )
        )
        .otherwise(pl.col("news_texts"))
        .alias("news_texts")
    )
    res = audit_gold_panel(bad_texts, bars=bars, news=news, cboe=cboe)
    assert any(i["code"] == "tier1_texts_mismatch" for i in res["issues"])

    quiet_date = panel.filter(pl.col("has_news") == 0.0).get_column("session_date")[0]
    quiet_bad = panel.with_columns(
        pl.when(pl.col("session_date") == quiet_date)
        .then(pl.lit(1, dtype=pl.Int64))
        .otherwise(pl.col("n_news_bucket"))
        .alias("n_news_bucket")
    )
    res = audit_gold_panel(quiet_bad)
    assert any(i["code"] == "quiet_day_feature_inconsistency" for i in res["issues"])

    bad_finite = panel.with_columns(pl.lit(float("nan")).alias("z_f"))
    res = audit_gold_panel(bad_finite)
    assert any(i["code"] == "panel_nonfinite_values" for i in res["issues"])


def test_audit_gold_panel_schema_lists_and_raw_frame_mutations() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    panel = build_volatility_panel(bars, news, cboe, sf)
    res = audit_gold_panel(panel.drop("z_f"))
    assert any(i["code"] == "missing_panel_columns" for i in res["issues"])
    res = audit_gold_panel(panel.with_columns(pl.col("z_f").cast(pl.String).alias("z_f")))
    assert any(i["code"] == "panel_schema_dtype_mismatch" for i in res["issues"])
    res = audit_gold_panel(panel.reverse())
    assert any(i["code"] == "sessions_not_sorted" for i in res["issues"])
    res = audit_gold_panel(panel.head(1).with_columns(pl.col("z_f").cast(pl.Float64)))
    assert any(i["code"] == "too_few_eligible_rows" for i in res["issues"])

    bad_lists = panel.with_columns(
        pl.lit(None).cast(pl.List(pl.String)).alias("news_texts"),
        pl.lit(None).cast(pl.List(pl.Float64)).alias("news_dt_hours"),
    )
    res = audit_gold_panel(bad_lists)
    assert any(i["code"] == "panel_required_null_news_texts" for i in res["issues"])

    bad_bars = bars.with_columns(pl.col("open").cast(pl.String))
    res = audit_gold_panel(panel, bars=bad_bars)
    assert any(i["code"] == "raw_bars_schema_mismatch" for i in res["issues"])
    bad_news_dtype = news.with_columns(pl.col("created_at_utc").cast(pl.String))
    res = audit_gold_panel(panel, news=bad_news_dtype)
    assert any(i["code"] == "raw_news_schema_mismatch" for i in res["issues"])
    bad_cboe = cboe.with_columns(pl.col("vix_close").cast(pl.String))
    res = audit_gold_panel(panel, cboe=bad_cboe)
    assert any(i["code"] == "raw_cboe_schema_mismatch" for i in res["issues"])

    bad_tau = panel.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit(None, dtype=pl.Int64))
        .otherwise(pl.col("tau_utc_ns"))
        .alias("tau_utc_ns")
    )
    res = audit_gold_panel(bad_tau, news=news)
    assert any(i["code"] == "panel_required_null_tau_utc_ns" for i in res["issues"]) or any(
        i["code"] == "panel_invalid_tau_utc_ns_for_news_audit" for i in res["issues"]
    )
    res = audit_gold_panel(panel.with_columns(pl.col("session_date").cast(pl.String)))
    assert any(i["code"] == "panel_schema_dtype_mismatch" for i in res["issues"])


def test_build_panel_validates_inputs_and_parameters() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    for kwargs in (
        {"max_headlines": 0},
        {"max_headlines": 65},
        {"fast_half_life": 0.0},
        {"slow_half_life": 0.0},
        {"news_window_hours": 0.0},
    ):
        with pytest.raises(ValueError):
            build_volatility_panel(
                bars, news, cboe, sf, **cast("Any", kwargs)
            )
    with pytest.raises(ValueError):
        build_volatility_panel(
            bars, news, cboe, pl.concat([sf, sf.head(1)])
        )
    with pytest.raises(ValueError):
        build_volatility_panel(
            bars.drop("open"), news, cboe, sf
        )
    with pytest.raises(ValueError):
        build_volatility_panel(
            bars, news.drop("headline"), cboe, sf
        )
    with pytest.raises(ValueError):
        build_volatility_panel(
            bars, news, cboe.drop("skew_close"), sf
        )
    empty_panel = build_volatility_panel(
        bars, news.head(0), cboe, sf
    )
    assert (empty_panel.get_column("has_news") == 0.0).all()

    # Generic surface adapter matches vendor CBOE adapter bit for bit.
    book = cboe_frame_to_surface_book(cboe)
    surface_panel = build_volatility_panel_from_surface(
        bars, news, book, sf
    )
    vendor_panel = build_volatility_panel(
        bars, news, cboe, sf
    )
    assert vendor_panel.equals(surface_panel)


def test_causality_gate_two_session_random_pivot_never_selects_terminal() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    for seed in range(10):
        report = assert_causal_prefix_invariance(
            bars,
            news,
            cboe,
            sf,
            n_random_pivots=1,
            seed=seed,
            builder_kwargs={},
            raise_on_fail=False,
        )
        assert report["passed"] is True
        assert report["pivots"][0]["pivot_date"] != str(sf["session_date"][-1])


def test_news_window_and_strict_cutoff_exact_on_crafted_series() -> None:
    base_ns = 1_700_000_000_000_000_000
    cfg = PanelConfig()
    news = pl.DataFrame(
        {
            "article_id": ["a", "b"],
            "created_at_utc": [
                dt.datetime.fromtimestamp((base_ns - 2 * 3_600_000_000_000) / 1e9, tz=dt.UTC),
                dt.datetime.fromtimestamp((base_ns - 3_600_000_000_000) / 1e9, tz=dt.UTC),
            ],
            "headline": ["first article", "second article"],
            "summary": [None, None],
        }
    )
    index = build_news_index(news, np.asarray([base_ns], dtype=np.int64), 1)
    feats = compute_news_features(
        session_idx=0,
        tau_ns=base_ns,
        news_index=index,
        cfg=cfg,
    )
    assert feats["has_news"] is True and feats["n_news_bucket"] == 2
    assert feats["news_texts"] == ["first article", "second article"]
    assert feats["news_dt_hours"] == pytest.approx([2.0, 1.0], abs=1e-12)
    # An article created at or after the cutoff never enters the bucket or window.
    boundary = pl.DataFrame(
        {
            "article_id": ["c", "d"],
            "created_at_utc": [
                dt.datetime.fromtimestamp(base_ns / 1e9, tz=dt.UTC),
                dt.datetime.fromtimestamp((base_ns + 1_000_000_000) / 1e9, tz=dt.UTC),
            ],
            "headline": ["exact cutoff", "future article"],
            "summary": [None, None],
        }
    )
    future_index = build_news_index(boundary, np.asarray([base_ns], dtype=np.int64), 1)
    future_feats = compute_news_features(
        session_idx=0,
        tau_ns=base_ns,
        news_index=future_index,
        cfg=cfg,
    )
    assert future_feats["has_news"] is False
    assert future_feats["n_news_bucket"] == 0
    assert future_feats["news_texts"] == [] and future_feats["news_dt_hours"] == []
