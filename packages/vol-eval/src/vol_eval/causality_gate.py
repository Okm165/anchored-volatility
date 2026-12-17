"""Causality gates: bit-exact prefix invariance proofs under future-input corruption."""

from __future__ import annotations

import datetime as dt
import struct
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
from vol_core.validation import require_int
from vol_core.values import parse_iso_date
from vol_data.schemas import NEWS_SCHEMA
from vol_features.panel_builder import build_volatility_panel
from vol_features.panel_schema import PANEL_DECISION_COLUMNS, PANEL_OUTCOME_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

DECISION_FEATURE_COLUMNS: tuple[str, ...] = PANEL_DECISION_COLUMNS

_OUTCOME_COLUMNS: frozenset[str] = frozenset(PANEL_OUTCOME_COLUMNS)


def bit_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, float) and isinstance(b, float)):
            return False
        return struct.pack("<d", a) == struct.pack("<d", b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))):
            return False
        a_items = cast("list[object] | tuple[object, ...]", a)
        b_items = cast("list[object] | tuple[object, ...]", b)
        if len(a_items) != len(b_items):
            return False
        return all((bit_equal(x, y) for x, y in zip(a_items, b_items, strict=True)))
    if isinstance(a, np.generic):
        return bit_equal(a.item(), b.item() if isinstance(b, np.generic) else b)
    return bool(a == b)


def corrupt_bars(bars: pl.DataFrame, tau_ns: int) -> pl.DataFrame:
    ts_ns = pl.col("ts_utc").dt.timestamp("ns")
    future_bar = ts_ns >= tau_ns
    return bars.with_columns(
        [
            pl.when(future_bar).then(pl.col(c) * 1.37).otherwise(pl.col(c)).alias(c)
            for c in ("open", "high", "low", "close")
        ]
        + [
            pl.when(future_bar)
            .then((pl.col("volume") * 2 + 7).cast(pl.Int64))
            .otherwise(pl.col("volume"))
            .alias("volume")
        ]
    )


def corrupt_cboe(cboe: pl.DataFrame, pivot_date: dt.date) -> pl.DataFrame:
    cboe_future = pl.col("session_date") >= pivot_date
    return cboe.with_columns(
        [
            pl.when(cboe_future).then(pl.col(c) * 1.43 + 3.1).otherwise(pl.col(c)).alias(c)
            for c in ("vix_close", "vix3m_close")
        ]
        + [
            pl.when(cboe_future)
            .then(
                pl.when(pl.col(c).is_not_null()).then(pl.col(c) * 1.27 + 1.0).otherwise(pl.col(c))
            )
            .otherwise(pl.col(c))
            .alias(c)
            for c in ("vvix_close", "skew_close")
        ]
    )


def corrupt_news(news: pl.DataFrame, tau_ns: int, injected_article_id: str) -> pl.DataFrame:
    created_ns = pl.col("created_at_utc").dt.timestamp("ns")
    news_before = news.filter(created_ns < tau_ns)
    fake_ts = dt.datetime.fromtimestamp((tau_ns + 60000000000) / 1000000000.0, tz=dt.UTC)
    fake_schema = news.schema if news.height > 0 else NEWS_SCHEMA
    fake = pl.DataFrame(
        {
            "article_id": [injected_article_id],
            "created_at_utc": [fake_ts],
            "source": ["LeakCanary"],
            "headline": ["Emergency crisis warning injected after decision cutoff"],
            "summary": ["This article must never influence any earlier feature row."],
        },
        schema=fake_schema,
    )
    if news.height == 0:
        return fake
    return pl.concat([news_before, fake], how="vertical").sort(["created_at_utc", "article_id"])


def _resolve_pivots(
    all_dates: list[dt.date],
    tau_map: dict[dt.date, Any],
    *,
    pivots: Sequence[dt.date] | None,
    n_random_pivots: int,
    seed: int,
) -> list[dt.date]:
    if pivots is not None:
        chosen: list[dt.date] = []
        for p in pivots:
            parsed = parse_iso_date(p)
            if parsed is None or parsed not in tau_map:
                raise ValueError(f"Pivot {p} is not an XNYS session in sessions frame")
            chosen.append(parsed)
        return chosen
    n_random_pivots = require_int("n_random_pivots", n_random_pivots, minimum=0)
    seed = require_int("seed", seed, minimum=0)
    if n_random_pivots == 0:
        return []
    if len(all_dates) <= n_random_pivots:
        return list(all_dates)
    rng = np.random.default_rng(seed)
    candidates = all_dates[1:-1] if len(all_dates) > 2 else all_dates[:-1]
    if not candidates:
        return []
    idx = sorted(
        rng.choice(
            len(candidates), size=min(n_random_pivots, len(candidates)), replace=False
        ).tolist()
    )
    return [candidates[i] for i in idx]


def compare_pivot_frames(
    original: pl.DataFrame,
    perturbed: pl.DataFrame,
    *,
    pivot_date: dt.date,
    tau_ns: int,
    compare_cols: list[str],
    missing_cols: list[str],
) -> dict[str, Any]:
    orig_slice = original.filter(pl.col("session_date") <= pivot_date).sort("session_date")
    pert_slice = perturbed.filter(pl.col("session_date") <= pivot_date).sort("session_date")
    result: dict[str, Any] = {
        "pivot_date": pivot_date.isoformat(),
        "tau_utc_ns": tau_ns,
        "rows_compared": orig_slice.height,
        "columns_checked": len(compare_cols),
        "missing_columns": missing_cols,
        "mismatches": [],
        "passed": True,
    }
    if orig_slice.height != pert_slice.height:
        result["passed"] = False
        result["mismatches"].append(
            {"column": "__row_count__", "expected": orig_slice.height, "actual": pert_slice.height}
        )
        return result
    for col in compare_cols:
        a_vals = orig_slice.get_column(col).to_list()
        b_vals = pert_slice.get_column(col).to_list()
        for row_i, (av, bv) in enumerate(zip(a_vals, b_vals, strict=True)):
            if not bit_equal(av, bv):
                result["passed"] = False
                result["mismatches"].append(
                    {
                        "column": col,
                        "row": row_i,
                        "session_date": str(orig_slice.get_column("session_date")[row_i]),
                        "expected": repr(av),
                        "actual": repr(bv),
                    }
                )
                break
        if len(result["mismatches"]) >= 20:
            break
    return result


def _future_output_changed(
    original: pl.DataFrame,
    perturbed: pl.DataFrame,
    pivot_date: dt.date,
    compare_cols: list[str],
) -> bool:
    future_orig = original.filter(pl.col("session_date") > pivot_date).sort("session_date")
    future_pert = perturbed.filter(pl.col("session_date") > pivot_date).sort("session_date")
    if future_orig.height != future_pert.height:
        return True
    for col in compare_cols:
        if col not in future_orig.columns or col not in future_pert.columns:
            continue
        if any(
            not bit_equal(a, b)
            for a, b in zip(
                future_orig.get_column(col).to_list(),
                future_pert.get_column(col).to_list(),
                strict=True,
            )
        ):
            return True
    return False


def _validate_causality_inputs(
    bars: pl.DataFrame,
    news: pl.DataFrame,
    cboe: pl.DataFrame,
    sessions: pl.DataFrame,
    columns: Sequence[str],
) -> list[str]:
    sessions_obj = cast("object", sessions)
    if not isinstance(sessions_obj, pl.DataFrame):
        raise ValueError("sessions must be a Polars DataFrame")
    bars_obj = cast("object", bars)
    news_obj = cast("object", news)
    if not isinstance(bars_obj, pl.DataFrame) or not isinstance(news_obj, pl.DataFrame):
        raise ValueError("bars and news must be Polars DataFrames")
    cboe_obj = cast("object", cboe)
    if not isinstance(cboe_obj, pl.DataFrame):
        raise ValueError("cboe must be a Polars DataFrame")
    sessions_frame = sessions_obj
    for required_col in ("session_date", "tau_utc_ns"):
        if required_col not in sessions_frame.columns:
            raise ValueError(f"sessions frame missing required column {required_col!r}")
    columns_obj = cast("object", columns)
    column_items = cast("list[object] | tuple[object, ...]", columns_obj)
    column_list: list[str] = []
    for raw_col in column_items:
        if not isinstance(raw_col, str) or not raw_col:
            raise ValueError("columns must be a non-empty sequence of column names")
        column_list.append(raw_col)
    if not column_list:
        raise ValueError("columns must be a non-empty sequence of column names")
    return column_list


def _audit_pivot(
    original: pl.DataFrame,
    bars: pl.DataFrame,
    news: pl.DataFrame,
    cboe: pl.DataFrame,
    sessions: pl.DataFrame,
    *,
    pivot_date: dt.date,
    tau_ns: int,
    compare_cols: list[str],
    missing_cols: list[str],
    builder: Callable[..., pl.DataFrame],
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    bars_p = corrupt_bars(bars, tau_ns)
    news_p = corrupt_news(news, tau_ns, f"leak-canary-{pivot_date.isoformat()}")
    cboe_p = corrupt_cboe(cboe, pivot_date)
    perturbed = builder(bars_p, news_p, cboe_p, sessions, **kwargs)
    pivot_result = compare_pivot_frames(
        original,
        perturbed,
        pivot_date=pivot_date,
        tau_ns=tau_ns,
        compare_cols=compare_cols,
        missing_cols=missing_cols,
    )
    if (
        pivot_result["passed"]
        and compare_cols
        and not _future_output_changed(original, perturbed, pivot_date, compare_cols)
    ):
        pivot_result["passed"] = False
        pivot_result["mismatches"].append(
            {
                "column": "__future_perturbation__",
                "detail": (
                    "builder output on rows after pivot did not change when future "
                    "inputs were corrupted (vacuous/non-responsive builder)"
                ),
            }
        )
    return pivot_result


def assert_causal_prefix_invariance(
    bars: pl.DataFrame,
    news: pl.DataFrame,
    cboe: pl.DataFrame,
    sessions: pl.DataFrame,
    *,
    pivots: Sequence[dt.date] | None = None,
    n_random_pivots: int = 3,
    seed: int = 123,
    builder: Callable[..., pl.DataFrame] = build_volatility_panel,
    columns: Sequence[str] = DECISION_FEATURE_COLUMNS,
    builder_kwargs: Mapping[str, Any] | None = None,
    original_panel: pl.DataFrame | None = None,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Bit-exact future-destruction proof across one or more decision-clock pivots.

    When ``original_panel`` is ``None`` (standalone calls/tests), the clean panel
    is built once for comparison.  Callers that have already built and audited
    the clean panel (``prepare_from_bronze``) may pass it via ``original_panel``
    to avoid one redundant full rebuild; each pivot still rebuilds the panel from
    future-corrupted inputs and asserts bit-equality on all rows at or before
    the pivot.
    """
    column_list = _validate_causality_inputs(bars, news, cboe, sessions, columns)
    panel_obj = cast("object", original_panel)
    if panel_obj is not None and not isinstance(panel_obj, pl.DataFrame):
        raise ValueError("original_panel must be a Polars DataFrame when provided")
    sess_sorted = sessions.sort("session_date")
    all_dates = [d for d in sess_sorted.get_column("session_date").to_list()]
    if not all_dates:
        raise ValueError("sessions frame is empty")
    tau_map = dict(zip(all_dates, sess_sorted.get_column("tau_utc_ns").to_list(), strict=True))
    chosen = _resolve_pivots(
        all_dates, tau_map, pivots=pivots, n_random_pivots=n_random_pivots, seed=seed
    )
    if not chosen:
        raise ValueError("At least one pivot session is required for the causality proof")
    kwargs = dict(builder_kwargs) if builder_kwargs is not None else {}
    if "max_headlines" in kwargs and (
        isinstance(kwargs["max_headlines"], bool)
        or not isinstance(kwargs["max_headlines"], int)
        or not 1 <= kwargs["max_headlines"] <= 64
    ):
        raise ValueError("builder_kwargs max_headlines must be an integer in [1, 64]")
    original = (
        original_panel
        if original_panel is not None
        else builder(bars, news, cboe, sessions, **kwargs)
    )
    unclassified_cols = sorted(
        set(original.columns) - set(DECISION_FEATURE_COLUMNS) - _OUTCOME_COLUMNS - set(column_list)
    )
    compare_cols = [c for c in column_list if c in original.columns]
    missing_cols = [c for c in column_list if c not in original.columns]
    results = [
        _audit_pivot(
            original,
            bars,
            news,
            cboe,
            sessions,
            pivot_date=pivot_date,
            tau_ns=int(tau_map[pivot_date]),
            compare_cols=compare_cols,
            missing_cols=missing_cols,
            builder=builder,
            kwargs=kwargs,
        )
        for pivot_date in chosen
    ]
    serializable_kwargs: dict[str, object] = {}
    for key, value in kwargs.items():
        if isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
            serializable_kwargs[key] = value
        elif callable(value):
            name = getattr(value, "__name__", type(value).__name__)
            serializable_kwargs[key] = f"<callable:{name}>"
        else:
            serializable_kwargs[key] = f"<{type(value).__name__}>"
    report = {
        "passed": all(r["passed"] for r in results) and not missing_cols and not unclassified_cols,
        "n_pivots": len(chosen),
        "pivots": results,
        "columns": list(compare_cols),
        "missing_columns": missing_cols,
        "unclassified_columns": unclassified_cols,
        "builder_kwargs": serializable_kwargs,
    }
    if not report["passed"] and raise_on_fail:
        bad = [r for r in results if not r["passed"]]
        first = bad[0]["mismatches"][:3] if bad else missing_cols
        raise AssertionError(f"CAUSAL PREFIX INVARIANCE FAILED (future leakage): {first}")
    return report
