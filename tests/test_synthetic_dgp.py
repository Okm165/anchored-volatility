"""Synthetic DGP properties, data-processing anomalies, and clean-panel invariants.

Synthetic runs are strictly for pipeline/CI verification — never market evidence.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
from vol_core.values import to_utc_ns
from vol_data.calendar import UTC, session_frame, session_schedule
from vol_data.quality import audit_bars, audit_cboe, audit_news
from vol_data.synthetic import generate_synthetic_dataset
from vol_eval.audits import audit_gold_panel
from vol_features.panel_builder import build_volatility_panel

from tests.helpers import clean_synthetic


def test_synthetic_generator_determinism_calendar_and_volume_contract() -> None:
    start, end = "2024-01-02", "2024-07-10"
    ds1 = generate_synthetic_dataset(start, end, seed=7)
    ds2 = generate_synthetic_dataset(start, end, seed=7)
    ds3 = generate_synthetic_dataset(start, end, seed=8)
    assert ds1.bars.equals(ds2.bars)
    assert ds1.news.equals(ds2.news)
    assert ds1.cboe.equals(ds2.cboe)
    assert np.array_equal(ds1.latent_log_variance, ds2.latent_log_variance)
    assert not ds1.bars.equals(ds3.bars)
    # Every session has exactly expected bars (78 regular, 42 half-day)
    counts_df = ds1.bars.group_by("session_date").agg(pl.len().alias("n"))
    bar_counts: dict[dt.date, int] = {r["session_date"]: int(r["n"]) for r in counts_df.to_dicts()}
    for s in ds1.sessions:
        assert bar_counts[s.session_date] == s.expected_bars
        expected = 42 if s.is_half_day else 78
        assert s.expected_bars == expected
    assert any(s.is_half_day for s in ds1.sessions)
    # Daily consolidated spot volume is realistic (>5m shares/day), never IEX-like
    daily_vol = ds1.bars.group_by("session_date").agg(pl.col("volume").sum())
    vol_arr = daily_vol.get_column("volume").cast(pl.Float64).to_numpy()
    assert float(np.min(vol_arr)) > 5_000_000.0
    assert float(np.median(vol_arr)) > 20_000_000.0
    # Synthetic news never emits midnight-truncated timestamps and is strictly sorted
    news = ds1.news
    assert news.get_column("created_at_utc").is_sorted()
    midnight = news.filter(
        (pl.col("created_at_utc").dt.hour() == 0)
        & (pl.col("created_at_utc").dt.minute() == 0)
        & (pl.col("created_at_utc").dt.second() == 0)
    )
    assert midnight.height == 0
    # CBOE surface covers every XNYS session with positive, sensible volatility levels
    assert ds1.cboe.height == len(ds1.sessions)
    assert (ds1.cboe.get_column("vix_close") > 8.0).all()
    assert (ds1.cboe.get_column("vix_close") < 100.0).all()
    vix_ratio = (
        (ds1.cboe.get_column("vix3m_close") / ds1.cboe.get_column("vix_close"))
        .cast(pl.Float64)
        .to_numpy()
    )
    assert float(np.min(vix_ratio)) > 0.5 and float(np.max(vix_ratio)) < 2.0


def test_synthetic_clean_audits_and_panel_contract_have_no_anomalies() -> None:
    ds = generate_synthetic_dataset("2024-01-02", "2024-07-10", seed=7)
    now = dt.datetime(2026, 12, 15, tzinfo=UTC)
    bars, rep_b, quarantined = audit_bars(ds.bars, ds.sessions, now_utc=now)
    news, rep_n = audit_news(ds.news, ds.sessions, now_utc=now)
    cboe, rep_c = audit_cboe(ds.cboe, ds.sessions)
    assert not rep_b.has_errors and not rep_n.has_errors and not rep_c.has_errors
    assert quarantined.height == 0
    assert rep_b.stats["n_incomplete_sessions"] == 0
    assert rep_b.stats["n_sessions_with_bars"] == len(ds.sessions)
    assert rep_b.stats["max_abs_overnight_log_gap"] < 0.1
    assert rep_c.stats["missing_session_count"] == 0
    assert news.height == ds.news.height
    sf = session_frame(ds.sessions)
    panel = build_volatility_panel(bars, news, cboe, sf)
    # First two sessions cannot have complete aligned memory; third can
    first_rows = panel.head(3).to_dicts()
    assert first_rows[0]["has_prior_state"] is False
    assert first_rows[1]["has_prior_state"] is False
    assert first_rows[2]["has_prior_state"] is True
    assert first_rows[2]["prior_memory_days"] == 1
    qa = audit_gold_panel(panel, cboe=cboe)
    assert qa["passed"] is True
    assert qa["stats"]["n_errors"] == 0 and qa["stats"]["n_warnings"] == 0
    eligible = panel.filter(pl.col("model_eligible"))
    assert eligible.height > 100
    for c in ("ln_c_f", "ln_c_s", "ln_j_f", "z_f", "z_s"):
        assert eligible.filter(pl.col(c).is_null() | ~pl.col(c).is_finite()).height == 0


def test_synthetic_dgp_news_and_volatility_channels_are_present() -> None:
    _ds, bars, news, cboe, sessions, sf = clean_synthetic("2024-01-02", "2024-07-10", seed=7)
    panel = build_volatility_panel(bars, news, cboe, sf)
    comp = panel.filter(pl.col("session_complete"))
    rv = comp.get_column("rv").to_numpy().astype(float)
    dates = comp.get_column("session_date").to_list()
    latent_by_date = {
        s.session_date: float(v) for s, v in zip(sessions, _ds.latent_log_variance, strict=True)
    }
    shock_by_date = {
        s.session_date: float(v) for s, v in zip(sessions, _ds.latent_news_shock, strict=True)
    }
    latent = np.array([latent_by_date[d] for d in dates])
    shock = np.array([shock_by_date[d] for d in dates])
    assert float(np.corrcoef(np.log(rv), latent)[0, 1]) > 0.5
    shock_mask = shock > 0.8
    assert int(shock_mask.sum()) >= 5
    assert float(np.mean(rv[shock_mask])) > float(np.mean(rv[~shock_mask])) * 1.5
    # News count / negative wording is higher on positive-shock sessions
    taus = np.array([s.tau_utc_ns for s in sessions], dtype=np.int64)
    created = news.get_column("created_at_utc").dt.timestamp("ns").to_numpy().astype(np.int64)
    assigned = np.searchsorted(taus, created, side="right")
    counts = np.bincount(assigned[assigned < len(sessions)], minlength=len(sessions))
    assert float(np.mean(counts[shock_mask])) > float(np.mean(counts[~shock_mask]))
    # Jumps are actually detected in the BNS split
    jump_frac = float(comp.select((pl.col("j_jump") > 0).mean()).item())
    assert 0.01 < jump_frac < 0.35
    # Sanity: geometric identities hold with exact precision
    diff = np.max(
        np.abs(
            comp.get_column("c_cont").to_numpy()
            + comp.get_column("j_jump").to_numpy()
            - comp.get_column("rv").to_numpy()
        )
    )
    assert float(diff) < 1e-18
    assert math.isfinite(float(panel.select(pl.col("z_f").max()).item()))


def test_synthetic_dgp_bar_envelope_timestamps_first_gap_and_news_causality() -> None:
    ds = generate_synthetic_dataset("2024-01-02", "2024-03-28", seed=11)
    bars = ds.bars
    assert (bars.get_column("volume") > 0).all()
    assert bars.get_column("volume").dtype == pl.Int64
    env = bars.select(
        (pl.col("high") >= pl.col("open"))
        & (pl.col("high") >= pl.col("close"))
        & (pl.col("low") <= pl.col("open"))
        & (pl.col("low") <= pl.col("close"))
        & (pl.col("high") >= pl.col("low"))
        & (pl.col("low") > 0.0)
    )
    assert env.to_series().all()
    grid = 300 * 1_000_000_000
    ts_ns = bars.get_column("ts_utc").dt.timestamp("ns").to_numpy()
    assert np.all(ts_ns % grid == 0)
    by_session: dict[dt.date, list[int]] = {}
    for row in bars.iter_rows(named=True):
        by_session.setdefault(row["session_date"], []).append(to_utc_ns(row["ts_utc"]))
    for sess in ds.sessions[:40]:
        session_ts = sorted(by_session[sess.session_date])
        open_ns = sess.open_utc_ns
        close_ns = sess.close_utc_ns
        assert session_ts[0] == open_ns and session_ts[-1] == close_ns - grid
        assert len(session_ts) == sess.expected_bars
    # First session gap_days is measured from the prior XNYS session, even outside range.
    prior = session_schedule("2023-12-20", "2024-01-01")[-1]
    assert ds.sessions[0].session_date == dt.date(2024, 1, 2)
    assert ds.sessions[0].prev_session_date == prior.session_date
    assert ds.sessions[0].gap_days == (dt.date(2024, 1, 2) - prior.session_date).days

    # Every synthetic news timestamp is strictly pre-cutoff for its assigned decision session.
    taus = np.array([s.tau_utc_ns for s in ds.sessions], dtype=np.int64)
    created = ds.news.get_column("created_at_utc").dt.timestamp("ns").to_numpy().astype(np.int64)
    assigned = np.searchsorted(taus, created, side="right")
    in_range = assigned < len(taus)
    assert np.all(created[in_range] < taus[assigned[in_range]])
    assert ds.news.filter(pl.col("headline").str.len_chars() < 3).height == 0
