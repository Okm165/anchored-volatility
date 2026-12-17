"""Adapter and IO tests with mocked HTTP/Alpaca clients (no live credentials required)."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import polars as pl
import pytest
from vol_core.hashing import sha256_file
from vol_core.result import Err, Ok
from vol_data.adapters import (
    AlpacaBarsAdapter,
    AlpacaCredentials,
    AlpacaNewsAdapter,
    CboeAdapter,
    MonotonicRateLimiter,
    parse_cboe_csvs,
)
from vol_data.io import (
    dataframe_content_sha256,
    read_sha256_manifest,
    update_sha256_manifest,
    write_json_atomic,
    write_parquet_atomic,
    write_sha256_manifest_exact,
    write_text_atomic,
)

if TYPE_CHECKING:
    from pathlib import Path


class FixedClock:
    def __init__(self, value: dt.datetime) -> None:
        self.value = value

    def now_utc(self) -> dt.datetime:
        return self.value


def _no_sleep(_seconds: float) -> None:
    """Keep adapter rate limiting and backoff off the wall clock in tests."""


def test_credentials_from_env_aliases_and_missing() -> None:
    assert isinstance(AlpacaCredentials.from_env({}), Err)
    res1 = AlpacaCredentials.from_env({"APCA_API_KEY_ID": "k", "APCA_API_SECRET_KEY": "s"})
    res2 = AlpacaCredentials.from_env({"ALPACA_API_KEY": "k2", "ALPACA_SECRET_KEY": "s2"})
    assert isinstance(res1, Ok) and res1.value.api_key == "k"
    assert isinstance(res2, Ok) and res2.value.secret_key == "s2"
    err = AlpacaCredentials.from_env({})
    assert isinstance(err, Err) and "credentials" in err.error.message.lower()


def test_rate_limiter_spacing() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(dt_s: float) -> None:
        sleeps.append(dt_s)
        now[0] += dt_s

    rl = MonotonicRateLimiter(max_requests_per_minute=60, clock=lambda: now[0], sleep=fake_sleep)
    rl.acquire()
    rl.acquire()
    rl.acquire()
    assert len(sleeps) == 2
    assert all(abs(s - 1.0) < 1e-9 for s in sleeps)
    assert rl.count == 3
    with pytest.raises(ValueError):
        MonotonicRateLimiter(0)


# ---------------------------------------------------------------------------
# Bars adapter
# ---------------------------------------------------------------------------


def _bar(ts: dt.datetime, o: float, h: float, lo: float, c: float, v: float) -> SimpleNamespace:
    return SimpleNamespace(symbol="VTI", timestamp=ts, open=o, high=h, low=lo, close=c, volume=v)


@dataclass
class FakeBarClient:
    bars: list[Any]

    def __post_init__(self) -> None:
        self.requests: list[Any] = []

    def get_stock_bars(self, request: Any) -> Any:
        self.requests.append(request)
        return SimpleNamespace(data={"VTI": self.bars})


def test_alpaca_bars_adapter_request_parsing_and_limits() -> None:
    from alpaca.data.enums import Adjustment, DataFeed

    now = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.UTC)
    t0 = dt.datetime(2024, 1, 2, 14, 30, tzinfo=dt.UTC)
    bars = [
        _bar(t0, 100.0, 101.0, 99.5, 100.5, 1000.0),
        _bar(t0 + dt.timedelta(minutes=5), 100.5, 101.5, 100.0, 101.0, 2000.0),
        _bar(t0, 100.0, 101.0, 99.5, 100.5, 1000.0),  # exact duplicate row
    ]
    client = FakeBarClient(bars)
    adapter = AlpacaBarsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=client,
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
    )
    start = dt.datetime(2024, 1, 2, 0, 0, tzinfo=dt.UTC)
    end = dt.datetime(2024, 1, 3, 0, 0, tzinfo=dt.UTC)
    res = adapter.fetch_bars(start, end, "VTI")
    assert isinstance(res, Ok)
    df = res.value
    assert df.height == 2
    assert df.columns == [
        "entity_id",
        "ts_utc",
        "session_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert df.schema["ts_utc"] == pl.Datetime("ns", "UTC")
    assert df["session_date"][0] == dt.date(2024, 1, 2)
    assert df["volume"].dtype == pl.Int64
    assert len(client.requests) == 1
    req = client.requests[0]
    assert req.symbol_or_symbols == "VTI"
    assert req.feed == DataFeed.SIP
    assert req.adjustment == Adjustment.ALL
    assert req.timeframe.amount == 5 and req.timeframe.unit.value == "Min"
    # end <= now-20m cutoff and future end gets clamped
    res_clamped = adapter.fetch_bars(start, now - dt.timedelta(minutes=5))
    assert isinstance(res_clamped, Ok)
    assert adapter.rate_limiter is not None
    assert adapter.rate_limiter.count >= 2
    # start newer than cutoff -> Err
    late = adapter.fetch_bars(now - dt.timedelta(minutes=10), now)
    assert isinstance(late, Err) and "cutoff" in late.error.message
    # Naive datetime rejected
    naive = adapter.fetch_bars(start.replace(tzinfo=None), end)
    assert isinstance(naive, Err)
    flipped = adapter.fetch_bars(end, start)
    assert isinstance(flipped, Err)
    # Naive provider timestamp -> Err
    bad_client = FakeBarClient([_bar(t0.replace(tzinfo=None), 1, 1, 1, 1, 1)])
    adapter_bad = AlpacaBarsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=bad_client,
        clock=FixedClock(now),
        retries=1,
        sleep=_no_sleep,
    )
    res_bad = adapter_bad.fetch_bars(start, end)
    assert isinstance(res_bad, Err) and "naive" in res_bad.error.message.lower()


def test_alpaca_bars_adapter_403_actionable_and_chunking() -> None:
    now = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.UTC)
    start = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    end = dt.datetime(2024, 3, 15, tzinfo=dt.UTC)

    class ForbiddenClient:
        def __init__(self) -> None:
            self.calls = 0

        def get_stock_bars(self, request: Any) -> Any:
            self.calls += 1
            raise RuntimeError("403 forbidden: subscription does not permit SIP")

    fc = ForbiddenClient()
    adapter = AlpacaBarsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=fc,
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=2,
    )
    res = adapter.fetch_bars(start, end)
    assert isinstance(res, Err)
    assert "SIP historical bars unavailable" in res.error.message
    assert "standard Alpaca Basic" in res.error.message
    assert fc.calls == 1  # non-retryable error

    class RecordingClient:
        def __init__(self) -> None:
            self.requests: list[Any] = []

        def get_stock_bars(self, request: Any) -> Any:
            self.requests.append(request)
            ts = request.start.astimezone(dt.UTC) + dt.timedelta(minutes=30)
            return SimpleNamespace(data={"VTI": [_bar(ts, 100.0, 101.0, 99.0, 100.5, 500.0)]})

    rc = RecordingClient()
    adapter2 = AlpacaBarsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=rc,
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
        chunk_days=30,
    )
    res2 = adapter2.fetch_bars(start, end)
    assert isinstance(res2, Ok)
    assert len(rc.requests) >= 2  # 74 days / 30-day chunks -> 3 requests
    assert res2.value.height == len(rc.requests)
    assert res2.value.get_column("ts_utc").is_sorted()


# ---------------------------------------------------------------------------
# News adapter
# ---------------------------------------------------------------------------


class FakeNewsClient:
    def __init__(self, pages: list[dict[str, Any]], loop_token: bool = False) -> None:
        self.pages = pages
        self.calls: list[dict[str, Any]] = []
        self.loop_token = loop_token

    def get(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"path": path, **data})
        if self.loop_token:
            return {
                "news": [
                    {
                        "id": 1,
                        "created_at": "2024-01-02T12:00:00Z",
                        "source": "wire",
                        "headline": "Loop headline",
                        "summary": "x",
                    }
                ],
                "next_page_token": "same",
            }
        idx = 0
        if "page_token" in data:
            idx = int(data["page_token"].replace("tok-", ""))
        if idx >= len(self.pages):
            return {"news": []}
        page = dict(self.pages[idx])
        if idx + 1 < len(self.pages):
            page["next_page_token"] = f"tok-{idx + 1}"
        return page


def test_alpaca_news_adapter_pagination_created_at_only_and_limits() -> None:
    now = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.UTC)
    pages = [
        {
            "news": [
                {
                    "id": 101,
                    "created_at": "2024-01-02T12:00:00Z",
                    "updated_at": "2024-01-02T13:00:00Z",
                    "source": "wire",
                    "headline": "First headline",
                    "summary": "  summary text ",
                    "symbols": ["VTI"],
                }
            ]
        },
        {
            "news": [
                {
                    "id": 102,
                    "created_at": "2024-01-02T12:05:00+00:00",
                    "updated_at": "2024-01-05T00:00:00Z",
                    "source": "wire2",
                    "headline": "Second headline",
                    "summary": "   ",
                },
                {
                    "id": 101,
                    "created_at": "2024-01-02T12:00:00Z",
                    "updated_at": "2024-01-02T13:00:00Z",
                    "source": "wire",
                    "headline": "First headline duplicate",
                    "summary": None,
                },
            ]
        },
    ]
    client = FakeNewsClient(pages)
    adapter = AlpacaNewsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=client,
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
        chunk_hours=24,
    )
    start = dt.datetime(2024, 1, 2, 0, 0, tzinfo=dt.UTC)
    end = dt.datetime(2024, 1, 3, 0, 0, tzinfo=dt.UTC)
    res = adapter.fetch_news(start, end)
    assert isinstance(res, Ok)
    df = res.value
    assert df.height == 2
    assert df.columns == ["article_id", "created_at_utc", "source", "headline", "summary"]
    # Strictly created_at keyed; updated_at never stored or used
    assert "updated_at" not in df.columns
    row1 = df.filter(pl.col("article_id") == "101").to_dicts()[0]
    assert row1["created_at_utc"] == dt.datetime(2024, 1, 2, 12, 0, tzinfo=dt.UTC)
    assert row1["summary"] == "summary text"
    row2 = df.filter(pl.col("article_id") == "102").to_dicts()[0]
    assert row2["summary"] is None
    # Duplicate id kept first (earliest/sorted deterministic), not later edited duplicate
    assert row1["headline"] == "First headline"
    # Two pages fetched; request must be asc, limit 50, include_content False, no symbols filter
    assert len(client.calls) == 2
    first = client.calls[0]
    assert first["path"] == "/news"
    assert first["sort"] == "asc"
    assert first["limit"] == 50
    assert first["include_content"] is False
    assert "symbols" not in first
    assert "page_token" not in first
    assert client.calls[1]["page_token"] == "tok-1"
    assert adapter.rate_limiter is not None
    assert adapter.rate_limiter.count == 2
    # No timezone -> Err
    bad_pages = [
        {
            "news": [
                {
                    "id": 1,
                    "created_at": "2024-01-02T12:00:00",
                    "source": "s",
                    "headline": "h",
                    "summary": None,
                }
            ]
        }
    ]
    bad_adapter = AlpacaNewsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=FakeNewsClient(bad_pages),
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
    )
    res_bad = bad_adapter.fetch_news(start, end)
    assert isinstance(res_bad, Err) and "naive" in res_bad.error.message.lower()
    # Pagination loop guard
    loop_adapter = AlpacaNewsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=FakeNewsClient([], loop_token=True),
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
    )
    res_loop = loop_adapter.fetch_news(start, end)
    assert isinstance(res_loop, Err) and "pagination loop" in res_loop.error.message
    # Empty results -> empty typed frame Ok
    empty_adapter = AlpacaNewsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=FakeNewsClient([]),
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
    )
    res_empty = empty_adapter.fetch_news(start, end)
    assert isinstance(res_empty, Ok) and res_empty.value.height == 0
    assert res_empty.value.columns == [
        "article_id",
        "created_at_utc",
        "source",
        "headline",
        "summary",
    ]


# ---------------------------------------------------------------------------
# CBOE surface parser tests
# ---------------------------------------------------------------------------


def _cboe_payloads() -> dict[str, bytes]:
    return {
        "VIX": (
            b"DATE,OPEN,HIGH,LOW,CLOSE\n"
            b"01/02/2024,13.0,14.0,12.5,13.5\n"
            b"01/03/2024,13.5,15.0,13.0,14.2\n"
        ),
        "VIX3M": (
            b"DATE,OPEN,HIGH,LOW,CLOSE\n"
            b"01/02/2024,15.0,15.5,14.5,15.1\n"
            b"01/03/2024,15.1,16.0,15.0,15.4\n"
        ),
        "VVIX": b"\xef\xbb\xbfDATE,VVIX\n01/02/2024,80.5\n01/03/2024,82.0\n",
        "SKEW": b"DATE,SKEW\n01/02/2024,130.0\n01/03/2024,131.5\n",
    }


def test_parse_cboe_csvs_and_adapter() -> None:
    parsed = parse_cboe_csvs(_cboe_payloads())
    assert isinstance(parsed, Ok)
    df = parsed.value
    assert df.height == 2
    assert df.columns == ["session_date", "vix_close", "vix3m_close", "vvix_close", "skew_close"]
    assert df["session_date"][0] == dt.date(2024, 1, 2)
    assert (
        df["vix_close"][0] == 13.5 and df["vvix_close"][1] == 82.0 and df["skew_close"][1] == 131.5
    )
    missing = dict(_cboe_payloads())
    del missing["SKEW"]
    assert isinstance(parse_cboe_csvs(missing), Err)
    bad = dict(_cboe_payloads())
    bad["VIX"] = b"FOO,BAR\n1,2\n"
    assert isinstance(parse_cboe_csvs(bad), Err)
    # conflicting duplicate date is rejected before dedup
    dup = dict(_cboe_payloads())
    dup["VIX"] = (
        b"DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,13.0,14.0,12.5,13.5\n01/02/2024,13.0,14.0,12.5,13.9\n"
    )
    df_dup = parse_cboe_csvs(dup)
    assert isinstance(df_dup, Err)
    assert "conflicting duplicate dates" in df_dup.error.message
    # non-conflicting duplicate date keeps last
    dup_same = dict(_cboe_payloads())
    dup_same["VIX"] = (
        b"DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,13.0,14.0,12.5,13.5\n01/02/2024,13.0,14.0,12.5,13.5\n"
    )
    df_same = parse_cboe_csvs(dup_same)
    assert (
        isinstance(df_same, Ok)
        and df_same.value.filter(pl.col("session_date") == dt.date(2024, 1, 2))["vix_close"][0]
        == 13.5
    )

    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1].split("_")[0]
        payloads = _cboe_payloads()
        return httpx.Response(200, content=payloads[name])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = CboeAdapter(client=client)
    raw = adapter.fetch_raw()
    assert isinstance(raw, Ok) and set(raw.value) == {"VIX", "VIX3M", "VVIX", "SKEW"}
    filtered = adapter.fetch(dt.date(2024, 1, 3), dt.date(2024, 1, 3))
    assert isinstance(filtered, Ok) and filtered.value.height == 1
    assert filtered.value["session_date"][0] == dt.date(2024, 1, 3)
    client.close()

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    client_err = httpx.Client(transport=httpx.MockTransport(err_handler))
    res_err = CboeAdapter(client=client_err, retries=1).fetch_raw()
    assert isinstance(res_err, Err) and res_err.error.retryable
    client_err.close()


def test_io_atomic_parquet_json_and_hash_manifest(tmp_path: Path) -> None:
    df = pl.DataFrame({"b": [3, 1, 2], "a": ["c", "a", "b"]})
    p = tmp_path / "data" / "frame.parquet"
    h1 = write_parquet_atomic(df, p, sort_by=["a"], row_group_size=10)
    assert p.exists()
    assert h1 == sha256_file(p)
    assert not list(p.parent.glob("*.tmp.*"))
    loaded = pl.read_parquet(p)
    assert loaded.get_column("a").to_list() == ["a", "b", "c"]
    h2 = write_parquet_atomic(df, p, sort_by=["a"], row_group_size=10)
    assert h1 == h2
    assert dataframe_content_sha256(df) == dataframe_content_sha256(df.clone())
    assert dataframe_content_sha256(df) != dataframe_content_sha256(df.reverse())
    jp = tmp_path / "x.json"
    write_json_atomic(jp, {"b": 2, "a": 1})
    assert json.loads(jp.read_text()) == {"a": 1, "b": 2}
    assert write_text_atomic(tmp_path / "t.txt", "hello") == hashlib_sha256(b"hello")
    manifest_path = tmp_path / "sha256sums.json"
    m1 = update_sha256_manifest(manifest_path, {"z": "2", "a": "1"})
    m2 = update_sha256_manifest(manifest_path, {"m": "3"})
    assert list(m1.keys()) == ["a", "z"]
    assert list(m2.keys()) == ["a", "m", "z"]  # sorted deterministically
    assert json.loads(manifest_path.read_text()) == m2


def hashlib_sha256(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def test_write_sha256_manifest_exact_drops_stale_entries(tmp_path: Path) -> None:
    path = tmp_path / "sha256sums.json"
    update_sha256_manifest(path, {"a": "1", "b": "2"})
    assert json.loads(path.read_text()) == {"a": "1", "b": "2"}
    write_sha256_manifest_exact(path, {"b": "3"})
    assert json.loads(path.read_text()) == {"b": "3"}


def test_alpaca_news_adapter_detects_multitoken_pagination_cycle() -> None:
    class CycleClient:
        def __init__(self) -> None:
            self.calls = 0

        def get(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
            del path
            self.calls += 1
            token = data.get("page_token")
            nxt = {None: "tok-a", "tok-a": "tok-b", "tok-b": "tok-a"}[token]
            return {"news": [], "next_page_token": nxt}

    now = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.UTC)
    client = CycleClient()
    adapter = AlpacaNewsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=client,
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
    )
    res = adapter.fetch_news(
        dt.datetime(2024, 1, 2, tzinfo=dt.UTC), dt.datetime(2024, 1, 3, tzinfo=dt.UTC)
    )
    assert isinstance(res, Err) and "pagination loop" in res.error.message
    assert client.calls == 3


def test_alpaca_news_earliest_available_probe() -> None:
    now = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.UTC)
    pages = [
        {
            "news": [
                {
                    "id": 501,
                    "created_at": "2026-04-29T02:31:18Z",
                    "source": "wire",
                    "headline": "Earliest available article",
                    "summary": None,
                }
            ]
        }
    ]
    client = FakeNewsClient(pages)
    adapter = AlpacaNewsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=client,
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
    )
    res = adapter.earliest_available(
        dt.datetime(2024, 1, 1, tzinfo=dt.UTC), dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
    )
    assert isinstance(res, Ok)
    assert res.value == dt.datetime(2026, 4, 29, 2, 31, 18, tzinfo=dt.UTC)
    call = client.calls[-1]
    assert call["sort"] == "asc" and call["limit"] == 1
    # Empty range -> Ok(None)
    empty = AlpacaNewsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=FakeNewsClient([]),
        clock=FixedClock(now),
        sleep=_no_sleep,
        retries=1,
    )
    res_empty = empty.earliest_available(
        dt.datetime(2024, 1, 1, tzinfo=dt.UTC), dt.datetime(2024, 1, 2, tzinfo=dt.UTC)
    )
    assert isinstance(res_empty, Ok) and res_empty.value is None
    # Future start -> Err
    res_future = empty.earliest_available(
        dt.datetime(2027, 1, 1, tzinfo=dt.UTC), dt.datetime(2027, 1, 2, tzinfo=dt.UTC)
    )
    assert isinstance(res_future, Err)


def test_iter_time_chunks_rejects_nonpositive_step() -> None:
    from vol_data.adapters.base import iter_time_chunks

    start = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    end = dt.datetime(2024, 1, 2, tzinfo=dt.UTC)
    for step in (dt.timedelta(0), dt.timedelta(seconds=-1)):
        with pytest.raises(ValueError, match="positive timedelta"):
            list(iter_time_chunks(start, end, step))
    chunks = list(iter_time_chunks(start, end, dt.timedelta(hours=10)))
    assert chunks == [
        (start, start + dt.timedelta(hours=10)),
        (start + dt.timedelta(hours=10), start + dt.timedelta(hours=20)),
        (start + dt.timedelta(hours=20), end),
    ]


def test_with_retries_preserves_retryability_and_propagates_base_exceptions() -> None:
    from vol_data.adapters import with_retries

    calls: list[int] = []
    sleeps: list[float] = []

    class Transient(Exception):
        status_code = 429

    def always_403() -> str:
        calls.append(1)
        raise RuntimeError("403 forbidden: not retryable")

    res_nr = with_retries(
        always_403,
        source="test",
        retries=3,
        base_sleep=0.5,
        sleep=sleeps.append,
    )
    assert isinstance(res_nr, Err)
    assert res_nr.error.retryable is False
    assert len(calls) == 1 and sleeps == []

    calls.clear()

    def flaky() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise Transient("slow down")
        return "ok"

    res_ok = with_retries(
        flaky,
        source="test",
        retries=3,
        base_sleep=0.25,
        sleep=sleeps.append,
    )
    assert isinstance(res_ok, Ok) and res_ok.value == "ok"
    assert len(calls) == 2 and sleeps == [0.25]

    calls.clear()
    sleeps.clear()

    def always_429() -> str:
        calls.append(1)
        raise Transient("still throttled")

    res_retry = with_retries(
        always_429,
        source="test",
        retries=3,
        base_sleep=0.1,
        sleep=sleeps.append,
    )
    assert isinstance(res_retry, Err) and res_retry.error.retryable is True
    assert len(calls) == 3 and sleeps == [0.1, 0.2]

    def interrupted() -> str:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        with_retries(interrupted, source="test", retries=2)

    # Explicit exception.retryable flag wins over message heuristics.
    class ExplicitRetryable(Exception):
        retryable = True

    class ExplicitNonRetryable(Exception):
        retryable = False

    calls.clear()
    sleeps.clear()

    def explicit_retryable() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ExplicitRetryable("opaque backend error")
        return "done"

    res_explicit = with_retries(
        explicit_retryable,
        source="test",
        retries=3,
        base_sleep=0.5,
        sleep=sleeps.append,
    )
    assert isinstance(res_explicit, Ok) and res_explicit.value == "done"
    assert len(calls) == 3 and sleeps == [0.5, 1.0]

    calls.clear()
    sleeps.clear()

    def explicit_nonretryable() -> str:
        calls.append(1)
        raise ExplicitNonRetryable("timeout while parsing response")

    res_hard = with_retries(
        explicit_nonretryable,
        source="test",
        retries=3,
        base_sleep=0.5,
        sleep=sleeps.append,
    )
    assert isinstance(res_hard, Err) and res_hard.error.retryable is False
    assert len(calls) == 1 and sleeps == []


def test_cboe_adapter_retries_transient_http_and_rejects_all_null() -> None:
    attempts: dict[str, int] = {k: 0 for k in ("VIX", "VIX3M", "VVIX", "SKEW")}
    payloads = _cboe_payloads()

    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1].split("_")[0]
        attempts[name] += 1
        if name == "VIX" and attempts[name] == 1:
            return httpx.Response(503, text="temporary outage")
        return httpx.Response(200, content=payloads[name])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = CboeAdapter(client=client, retries=2, backoff_seconds=0.0, sleep=lambda _: None)
    res = adapter.fetch_raw()
    assert isinstance(res, Ok) and set(res.value) == {"VIX", "VIX3M", "VVIX", "SKEW"}
    assert attempts["VIX"] == 2
    client.close()

    bad = dict(payloads)
    bad["VIX"] = b"DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,,,,,\n"
    bad_parsed = parse_cboe_csvs(bad)
    assert isinstance(bad_parsed, Err) and "no valid vix_close" in bad_parsed.error.message


def test_read_sha256_manifest_is_strict(tmp_path: Path) -> None:
    path = tmp_path / "sha256sums.json"
    assert read_sha256_manifest(path) == {}
    path.write_text('{"b": "2", "a": "1"}', encoding="utf-8")
    assert read_sha256_manifest(path) == {"b": "2", "a": "1"}
    for corrupt in ("{not json", "[]", '{"a": 1}', '{"a": "1", "a": "2"}'):
        path.write_text(corrupt, encoding="utf-8")
        with pytest.raises(ValueError):
            read_sha256_manifest(path)
