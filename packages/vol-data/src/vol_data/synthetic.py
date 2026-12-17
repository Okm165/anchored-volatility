"""Deterministic synthetic market/news/surface generator for offline tests and CI.

SYNTHETIC DATA ONLY — never scientific market evidence.  Uses the real XNYS
calendar and injects volatility clustering, jumps, leverage and a news channel so
the final cross-attention pipeline can be exercised end to end without network access.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl
from vol_core.validation import require_float, require_int
from vol_core.values import from_utc_ns

from vol_data.calendar import BAR_SECONDS, UTC, SessionInfo, session_schedule
from vol_data.contracts import validate_entity_id
from vol_data.schemas import BARS_SCHEMA, CBOE_SCHEMA, NEWS_SCHEMA

ORGS: Final[tuple[str, ...]] = (
    "Apex Capital",
    "Northstar Bank",
    "Atlas Fund",
    "Meridian Partners",
    "Harbor Trust",
    "Summit Holdings",
    "Orion Securities",
    "Cedar Financial",
    "Vanguard Macro",
    "Cobalt Advisors",
    "Titan Capital",
    "Beacon Investments",
    "Granite Bank",
    "Pinnacle Asset",
    "Zenith Group",
    "Crescent Fund",
    "Ironwood Partners",
    "Silverline Bank",
    "Redwood Holdings",
    "Canyon Advisors",
)


SECTORS: Final[tuple[str, ...]] = (
    "technology",
    "energy",
    "financials",
    "healthcare",
    "industrials",
    "retail",
    "semiconductors",
    "banks",
    "autos",
    "aerospace",
    "utilities",
    "materials",
    "telecom",
    "real estate",
    "transport",
    "consumer",
    "defense",
    "shipping",
    "mining",
    "media",
)


SHOCK_TEMPLATES: Final[tuple[str, ...]] = (
    "Emergency warning: {org} faces liquidity crisis as {sector} selloff deepens",
    "Central bank shock warning: {org} downgrade sparks {sector} plunge fears",
    "Market crisis alert: {org} collapse risk triggers {sector} selloff panic",
    "Breaking warning: {org} default fear hits {sector} as losses deepen",
    "Urgent risk alert: {org} investigation and downgrade pressure {sector} banks",
)


ROUTINE_TEMPLATES: Final[tuple[str, ...]] = (
    "Markets steady as investors await routine economic data",
    "Global equities steady while investors await economic data",
    "Investors await routine economic data as markets stay calm",
    "Markets stay calm as investors await economic data",
)


NEUTRAL_TEMPLATES: Final[tuple[str, ...]] = (
    "Trading desks monitor scheduled economic releases",
    "Analysts review quarterly outlook for equity markets",
    "Investors track scheduled Federal Reserve commentary",
    "Market participants await inflation and jobs data releases",
)


@dataclass(frozen=True, slots=True)
class SyntheticDataset:
    bars: pl.DataFrame
    news: pl.DataFrame
    cboe: pl.DataFrame
    sessions: list[SessionInfo]
    latent_log_variance: np.ndarray
    latent_news_shock: np.ndarray


def _build_news_text(template: str, org: str, sector: str) -> tuple[str, str]:
    headline = template.format(org=org, sector=sector)
    summary = f"{org} drew attention across {sector} desks during pre-open trading."
    return (headline, summary)


def _seasonal_profile() -> np.ndarray:
    """Smooth intraday variance seasonality profile, normalized to mean square 1."""
    grid = np.linspace(0.0, 1.0, 78)
    seasonal = 1.35 - 1.0 * (grid - 0.5) ** 2 * 2.0
    return seasonal / np.sqrt(np.mean(seasonal**2))


def _sample_session_bars(
    rng: np.random.Generator,
    sess: SessionInfo,
    *,
    entity_id: str,
    latent_variance: float,
    seasonal: np.ndarray,
    prev_close: float,
    jump_probability: float,
    shock_strength: float,
    u_t: float,
) -> tuple[list[dict[str, object]], float, float]:
    n_bars = sess.expected_bars
    bar_starts_ns = [sess.open_utc_ns + j * BAR_SECONDS * 1000000000 for j in range(n_bars)]
    season = seasonal[:n_bars]
    season = season / np.sqrt(np.mean(season**2))
    bar_sigma = np.sqrt(latent_variance / n_bars) * season
    bar_rets = rng.normal(0.0, bar_sigma)
    p_jump = min(0.5, jump_probability * (1.0 + 2.0 * shock_strength))
    if rng.random() < p_jump:
        jump_idx = int(rng.integers(1, n_bars - 1))
        jump_sign = -1.0 if u_t > 0 else float(rng.choice([-1.0, 1.0]))
        bar_rets[jump_idx] += jump_sign * np.sqrt(latent_variance) * float(rng.uniform(2.0, 4.0))
    overnight_gap = float(rng.normal(0.0, 0.0025))
    day_open = prev_close * float(np.exp(overnight_gap))
    closes = day_open * np.exp(np.cumsum(bar_rets))
    opens = np.concatenate([[day_open], closes[:-1]])
    daily_volume = float(np.exp(rng.normal(np.log(70000000.0), 0.18)))
    vol_weights = rng.uniform(0.6, 1.4, size=n_bars)
    vol_weights = vol_weights / vol_weights.sum()
    volumes = np.maximum(1, np.round(daily_volume * vol_weights)).astype(np.int64)
    wick_up = rng.uniform(0.0001, 0.0012, size=n_bars)
    wick_dn = rng.uniform(0.0001, 0.0012, size=n_bars)
    highs = np.maximum(opens, closes) * (1.0 + wick_up)
    lows = np.minimum(opens, closes) * (1.0 - wick_dn)
    rows: list[dict[str, object]] = []
    for j in range(n_bars):
        rows.append(
            {
                "entity_id": entity_id,
                "ts_utc": from_utc_ns(bar_starts_ns[j]),
                "session_date": sess.session_date,
                "open": float(opens[j]),
                "high": float(highs[j]),
                "low": float(lows[j]),
                "close": float(closes[j]),
                "volume": int(volumes[j]),
            }
        )
    close_t = float(closes[-1])
    daily_return = float(np.log(close_t / prev_close))
    return (rows, close_t, daily_return)


def _sample_cboe_row(
    rng: np.random.Generator, sess: SessionInfo, *, latent_variance: float, state: float, mu: float
) -> dict[str, object]:
    vix_level = 100.0 * np.sqrt(
        252.0 * max(0.5 * latent_variance + 0.5 * float(np.exp(mu + state)), 1e-08)
    )
    vix_level = float(np.clip(vix_level * float(np.exp(rng.normal(0.0, 0.05))), 8.0, 90.0))
    vix3m = float(np.clip(vix_level * float(np.exp(rng.normal(0.06, 0.035))), 8.0, 95.0))
    vvix = float(np.clip(85.0 + 4.0 * (vix_level - 15.0) + rng.normal(0, 4.0), 50.0, 200.0))
    skew = float(np.clip(125.0 + 0.4 * (vix_level - 15.0) + rng.normal(0, 4.0), 100.0, 170.0))
    return {
        "session_date": sess.session_date,
        "vix_close": vix_level,
        "vix3m_close": vix3m,
        "vvix_close": vvix,
        "skew_close": skew,
    }


def _news_bucket_window(
    sess: SessionInfo, idx: int, sessions: list[SessionInfo]
) -> tuple[dt.datetime, dt.datetime]:
    bucket_start = sess.tau_utc - dt.timedelta(hours=48) if idx == 0 else sessions[idx - 1].tau_utc
    bucket_end = sess.tau_utc
    latest = bucket_end - dt.timedelta(minutes=5)
    earliest = latest - dt.timedelta(hours=18)
    lo = max(bucket_start + dt.timedelta(seconds=1), earliest)
    if lo >= latest:
        lo = bucket_start + dt.timedelta(seconds=1)
    return (lo, latest)


def _choose_news_kind(
    rng: np.random.Generator, u_t: float, max_articles_per_day: int
) -> tuple[str, int]:
    if u_t > 0.35:
        return ("shock", int(rng.integers(2, max_articles_per_day + 1)))
    if u_t < -0.15:
        n = int(rng.integers(1, 5)) if rng.random() > 0.15 else 0
        return ("calm", n)
    r = rng.random()
    n = 0 if r < 0.3 else int(rng.integers(1, 4))
    return ("neutral", n)


def _make_article(
    rng: np.random.Generator, *, created: dt.datetime, kind: str, shock_strength: float
) -> dict[str, object]:
    if kind == "shock":
        tpl = SHOCK_TEMPLATES[int(rng.integers(0, len(SHOCK_TEMPLATES)))]
        org = ORGS[int(rng.integers(0, len(ORGS)))]
        sector = SECTORS[int(rng.integers(0, len(SECTORS)))]
        headline, summary = _build_news_text(tpl, org, sector)
        if shock_strength > 0.8 and rng.random() < 0.5:
            rare = f"{org.split()[0].lower()}{rng.integers(1000, 9999)}"
            headline = f"{headline} {rare}"
    elif kind == "calm":
        headline = ROUTINE_TEMPLATES[int(rng.integers(0, len(ROUTINE_TEMPLATES)))]
        summary = "Routine market commentary with stable outlook."
    else:
        headline = NEUTRAL_TEMPLATES[int(rng.integers(0, len(NEUTRAL_TEMPLATES)))]
        summary = None
    return {
        "created_at_utc": created,
        "source": ["SyntheticWire", "MarketSynthetic", "GlobalSynth"][int(rng.integers(0, 3))],
        "headline": headline,
        "summary": summary,
    }


def _sample_news_for_session(
    rng: np.random.Generator,
    sess: SessionInfo,
    idx: int,
    sessions: list[SessionInfo],
    *,
    u_t: float,
    shock_strength: float,
    max_articles_per_day: int,
    article_counter: int,
) -> tuple[list[dict[str, object]], int]:
    lo, latest = _news_bucket_window(sess, idx, sessions)
    lo_ts, hi_ts = (lo.timestamp(), latest.timestamp())
    kind, n_articles = _choose_news_kind(rng, u_t, max_articles_per_day)
    rows: list[dict[str, object]] = []
    for _ in range(n_articles):
        article_counter += 1
        ts_sec = float(rng.uniform(lo_ts, hi_ts))
        created = dt.datetime.fromtimestamp(ts_sec, tz=UTC).replace(microsecond=0)
        if created.hour == 0 and created.minute == 0 and (created.second == 0):
            created = created + dt.timedelta(seconds=1)
        article = _make_article(rng, created=created, kind=kind, shock_strength=shock_strength)
        rows.append({"article_id": f"syn-{article_counter:08d}", **article})
    return (rows, article_counter)


def _update_latent_state(
    rng: np.random.Generator,
    state: float,
    *,
    u_t: float,
    daily_return: float,
    latent_variance: float,
    gap_days: int,
) -> float:
    std_ret = np.sqrt(latent_variance)
    standardized_ret = daily_return / max(std_ret, 1e-08)
    gap_mult = 1.0 + 0.04 * max(0, gap_days - 1)
    new_state = (
        0.9 * state
        + 0.16 * u_t * 0.35
        + 0.1 * float(rng.normal())
        - 0.08 * standardized_ret
        + float(np.log(gap_mult))
    )
    return float(np.clip(new_state, -1.5, 1.5))


def _validate_generator_args(
    max_articles_per_day: int,
    entity_id: str,
    *,
    seed: int,
    start_price: float,
    base_daily_variance: float,
    jump_probability: float,
) -> None:
    require_int("max_articles_per_day", max_articles_per_day, minimum=2)
    validate_entity_id(entity_id)
    require_int("seed", seed, minimum=0)
    require_float("start_price", start_price, minimum=0.0, strictly_greater=True)
    require_float("base_daily_variance", base_daily_variance, minimum=0.0, strictly_greater=True)
    require_float("jump_probability", jump_probability, minimum=0.0, maximum=1.0)


def _finalize_frames(
    bars_rows: list[dict[str, object]],
    news_rows: list[dict[str, object]],
    cboe_rows: list[dict[str, object]],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    bars = pl.DataFrame(bars_rows, schema=BARS_SCHEMA).sort(["entity_id", "ts_utc"])
    news = (
        pl.DataFrame(news_rows, schema=NEWS_SCHEMA).sort(["created_at_utc", "article_id"])
        if news_rows
        else pl.DataFrame(schema=NEWS_SCHEMA)
    )
    cboe = pl.DataFrame(cboe_rows, schema=CBOE_SCHEMA).sort("session_date")
    return (bars, news, cboe)


def generate_synthetic_dataset(
    start_date: str | dt.date = "2014-01-01",
    end_date: str | dt.date = "2026-12-14",
    *,
    seed: int = 20261215,
    start_price: float = 300.0,
    base_daily_variance: float = 0.0001,
    jump_probability: float = 0.035,
    max_articles_per_day: int = 10,
    entity_id: str = "VTI",
) -> SyntheticDataset:
    """Generate deterministic synthetic raw frames (same schema as bronze inputs)."""
    _validate_generator_args(
        max_articles_per_day,
        entity_id,
        seed=seed,
        start_price=start_price,
        base_daily_variance=base_daily_variance,
        jump_probability=jump_probability,
    )
    sessions = session_schedule(start_date, end_date)
    if not sessions:
        raise ValueError("Synthetic date range contains no XNYS sessions")
    rng = np.random.default_rng(seed)
    seasonal = _seasonal_profile()
    mu = float(np.log(base_daily_variance))
    state = 0.0
    prev_close = float(start_price)
    bars_rows: list[dict[str, object]] = []
    news_rows: list[dict[str, object]] = []
    cboe_rows: list[dict[str, object]] = []
    log_v_path: list[float] = []
    shock_path: list[float] = []
    article_counter = 0
    for idx, sess in enumerate(sessions):
        u_t = float(rng.normal())
        shock_strength = max(0.0, u_t)
        log_v_t = mu + state + 0.32 * u_t
        log_v_t = float(np.clip(log_v_t, np.log(2e-05), np.log(0.004)))
        if sess.is_half_day:
            log_v_t += float(np.log(0.65))
        v_t = float(np.exp(log_v_t))
        log_v_path.append(log_v_t)
        shock_path.append(u_t)
        bar_rows, close_t, daily_return = _sample_session_bars(
            rng,
            sess,
            entity_id=entity_id,
            latent_variance=v_t,
            seasonal=seasonal,
            prev_close=prev_close,
            jump_probability=jump_probability,
            shock_strength=shock_strength,
            u_t=u_t,
        )
        bars_rows.extend(bar_rows)
        cboe_rows.append(_sample_cboe_row(rng, sess, latent_variance=v_t, state=state, mu=mu))
        news_part, article_counter = _sample_news_for_session(
            rng,
            sess,
            idx,
            sessions,
            u_t=u_t,
            shock_strength=shock_strength,
            max_articles_per_day=max_articles_per_day,
            article_counter=article_counter,
        )
        news_rows.extend(news_part)
        state = _update_latent_state(
            rng,
            state,
            u_t=u_t,
            daily_return=daily_return,
            latent_variance=v_t,
            gap_days=sess.gap_days,
        )
        prev_close = close_t
    bars, news, cboe = _finalize_frames(bars_rows, news_rows, cboe_rows)
    return SyntheticDataset(
        bars=bars,
        news=news,
        cboe=cboe,
        sessions=sessions,
        latent_log_variance=np.asarray(log_v_path, dtype=np.float64),
        latent_news_shock=np.asarray(shock_path, dtype=np.float64),
    )
