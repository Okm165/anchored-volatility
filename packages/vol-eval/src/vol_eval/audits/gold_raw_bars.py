"""Independent silver-bar cross-check for gold targets, BNS, returns and memory kernels."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from vol_core.audit import emit, issue
from vol_core.math_exact import (
    BnsDecomposition,
    NormalizedDecayMonoid,
    bns_decompose,
    studentized_pdv_leverage,
)
from vol_core.validation import missing_columns
from vol_core.values import coerce_date, coerce_finite_float, coerce_int, to_utc_ns
from vol_data.quality.report import is_utc_ns_datetime
from vol_features.panel_schema import DEFAULT_FAST_HALF_LIFE, DEFAULT_SLOW_HALF_LIFE

from vol_eval.audits.common import MismatchTally, approx_equal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vol_core.audit import AuditIssue


_BAR_REQUIRED = {"session_date", "ts_utc", "open", "close"}
_BAR_STEP_NS = 300 * 1_000_000_000


def _bar_dtype_problems(bars: pl.DataFrame) -> list[str]:
    bad: list[str] = []
    if bars.schema.get("session_date") != pl.Date:
        bad.append(f"session_date={bars.schema.get('session_date')}")
    ts_dtype = bars.schema.get("ts_utc")
    if not is_utc_ns_datetime(ts_dtype):
        bad.append(f"ts_utc={ts_dtype}")
    for col in ("open", "close"):
        dtype = bars.schema.get(col)
        if not (isinstance(dtype, pl.DataType) and dtype.is_numeric()):
            bad.append(f"{col}={dtype}")
    return bad


def _bars_by_session(
    bars: pl.DataFrame,
) -> tuple[dict[dt.date, tuple[list[int], np.ndarray, np.ndarray]], int]:
    grouped: dict[dt.date, tuple[list[int], list[float], list[float]]] = {}
    invalid_rows = 0
    for row in bars.sort(["session_date", "ts_utc"]).iter_rows(named=True):
        d = coerce_date(row.get("session_date"))
        ts_val = row.get("ts_utc")
        o_val = coerce_finite_float(row.get("open"))
        c_val = coerce_finite_float(row.get("close"))
        if (
            d is None
            or not isinstance(ts_val, dt.datetime)
            or ts_val.tzinfo is None
            or o_val is None
            or c_val is None
        ):
            invalid_rows += 1
            continue
        bucket = grouped.setdefault(d, ([], [], []))
        bucket[0].append(to_utc_ns(ts_val))
        bucket[1].append(o_val)
        bucket[2].append(c_val)
    out = {
        d: (ts, np.asarray(opens, dtype=np.float64), np.asarray(closes, dtype=np.float64))
        for d, (ts, opens, closes) in grouped.items()
    }
    return out, invalid_rows


def _expected_session(
    row: dict[str, object], grp: tuple[list[int], np.ndarray, np.ndarray] | None, expected_bars: int
) -> tuple[bool, BnsDecomposition | None, float | None]:
    if grp is None:
        return False, None, None
    ts_list, opens, closes = grp
    if expected_bars < 3 or len(ts_list) != expected_bars:
        return False, None, None
    open_val = row.get("open_utc")
    if not isinstance(open_val, dt.datetime) or open_val.tzinfo is None:
        return False, None, None
    open_ns = to_utc_ns(open_val)
    if any(ts != open_ns + j * _BAR_STEP_NS for j, ts in enumerate(ts_list)):
        return False, None, None
    if np.any(opens <= 0.0) or np.any(closes <= 0.0):
        return False, None, None
    rets = np.empty(len(closes), dtype=np.float64)
    rets[0] = math.log(float(closes[0]) / float(opens[0]))
    rets[1:] = np.log(closes[1:] / closes[:-1])
    if not np.all(np.isfinite(rets)):
        return False, None, None
    try:
        return True, bns_decompose(rets), float(closes[-1])
    except ValueError:
        return False, None, None


@dataclass
class _ExpectedBarRow:
    d: dt.date
    expected_bars: int
    actual_n: int
    got_n_bars: int | None
    expected_complete: bool
    bns: BnsDecomposition | None
    expected_ret: float | None
    expected_prior_memory_days: int = 0
    expected_has_prior_state: bool = False
    expected_c_f_mean: float | None = None
    expected_c_s_mean: float | None = None
    expected_j_f_mean: float | None = None
    expected_z_f: float = 0.0
    expected_z_s: float = 0.0


def _build_bar_expectations(
    panel_rows: list[dict[str, object]],
    dates_list: Sequence[dt.date | None],
    grouped: dict[dt.date, tuple[list[int], np.ndarray, np.ndarray]],
    *,
    fast_half_life: float,
    slow_half_life: float,
) -> list[_ExpectedBarRow | None]:
    expectations: list[_ExpectedBarRow | None] = []
    prev_complete_idx: int | None = None
    prev_complete_close: float | None = None
    ndm = NormalizedDecayMonoid()
    c_f, c_s, j_f, r_f, r_s = (ndm.empty for _ in range(5))
    memory_days = 0
    for i, row in enumerate(panel_rows):
        d = dates_list[i]
        if d is None:
            expectations.append(None)
            continue
        expected_bars = coerce_int(row.get("expected_bars")) or 0
        grp = grouped.get(d)
        actual_n = 0 if grp is None else len(grp[0])
        expected_complete, bns, close_last = _expected_session(row, grp, expected_bars)
        expected_ret: float | None = None
        if (
            expected_complete
            and close_last is not None
            and prev_complete_idx == i - 1
            and prev_complete_close is not None
            and prev_complete_close > 0.0
        ):
            cand = math.log(close_last / prev_complete_close)
            if math.isfinite(cand):
                expected_ret = cand
        has_prior = memory_days > 0
        expectations.append(
            _ExpectedBarRow(
                d=d,
                expected_bars=expected_bars,
                actual_n=actual_n,
                got_n_bars=coerce_int(row.get("n_bars")),
                expected_complete=expected_complete,
                bns=bns,
                expected_ret=expected_ret,
                expected_prior_memory_days=memory_days,
                expected_has_prior_state=has_prior,
                expected_c_f_mean=c_f.mean if c_f.w1 > 0.0 else None,
                expected_c_s_mean=c_s.mean if c_s.w1 > 0.0 else None,
                expected_j_f_mean=j_f.mean if j_f.w1 > 0.0 else None,
                expected_z_f=studentized_pdv_leverage(r_f, c_f) if has_prior else 0.0,
                expected_z_s=studentized_pdv_leverage(r_s, c_s) if has_prior else 0.0,
            )
        )
        if expected_complete and bns is not None:
            prev_complete_idx, prev_complete_close = i, close_last
        if expected_complete and bns is not None and expected_ret is not None:
            c_f = ndm.combine(c_f, ndm.from_regular_obs(bns.continuous, fast_half_life, 1.0))
            c_s = ndm.combine(c_s, ndm.from_regular_obs(bns.continuous, slow_half_life, 1.0))
            j_f = ndm.combine(j_f, ndm.from_regular_obs(bns.jump, fast_half_life, 1.0))
            r_f = ndm.combine(r_f, ndm.from_regular_obs(expected_ret, fast_half_life, 1.0))
            r_s = ndm.combine(r_s, ndm.from_regular_obs(expected_ret, slow_half_life, 1.0))
            memory_days += 1
    return expectations


def _compare_bar_expectations(
    panel_rows: list[dict[str, object]], expectations: list[_ExpectedBarRow | None]
) -> MismatchTally:
    acc = MismatchTally()
    for i, exp in enumerate(expectations):
        if exp is None:
            continue
        row = panel_rows[i]
        d = exp.d
        if exp.got_n_bars != exp.actual_n:
            acc.add("n_bars_bad", f"{d}: panel n_bars={row['n_bars']} silver={exp.actual_n}")
        panel_complete = bool(row.get("session_complete", False))
        if panel_complete != exp.expected_complete:
            acc.add("complete_bad", f"{d}: panel={panel_complete} expected={exp.expected_complete}")
        if exp.expected_complete and exp.bns is not None:
            if not approx_equal(row.get("rv"), exp.bns.rv, rel_tol=1e-11, abs_tol=1e-15):
                acc.add("target_bad", f"{d}: panel rv={row.get('rv')!r} bars rv={exp.bns.rv!r}")
            vals = (
                (row.get("bv"), exp.bns.bv, 1e-10, 1e-14),
                (row.get("tq"), exp.bns.tq, 1e-10, 1e-12),
                (row.get("bns_z_stat"), exp.bns.z_stat, 1e-10, 1e-10),
                (row.get("c_cont"), exp.bns.continuous, 1e-11, 1e-15),
                (row.get("j_jump"), exp.bns.jump, 1e-11, 1e-15),
            )
            if any(
                not approx_equal(got, expected, rel_tol=rt, abs_tol=at)
                for got, expected, rt, at in vals
            ):
                acc.add("bns_bad", f"{d}: panel/raw BNS components differ")
        if not approx_equal(
            row.get("daily_return"), exp.expected_ret, rel_tol=1e-10, abs_tol=1e-15
        ):
            acc.add(
                "return_bad",
                f"{d}: panel daily_return={row.get('daily_return')!r} "
                f"expected={exp.expected_ret!r}",
            )
        memory_ok = (
            coerce_int(row.get("prior_memory_days")) == exp.expected_prior_memory_days
            and bool(row.get("has_prior_state", False)) == exp.expected_has_prior_state
            and approx_equal(
                row.get("c_f_mean"), exp.expected_c_f_mean, rel_tol=1e-10, abs_tol=1e-15
            )
            and approx_equal(
                row.get("c_s_mean"), exp.expected_c_s_mean, rel_tol=1e-10, abs_tol=1e-15
            )
            and approx_equal(
                row.get("j_f_mean"), exp.expected_j_f_mean, rel_tol=1e-10, abs_tol=1e-15
            )
            and approx_equal(row.get("z_f"), exp.expected_z_f, rel_tol=1e-09, abs_tol=1e-12)
            and approx_equal(row.get("z_s"), exp.expected_z_s, rel_tol=1e-09, abs_tol=1e-12)
        )
        if not memory_ok:
            acc.add(
                "memory_bad",
                f"{d}: panel memory state differs from recomputed decay kernels "
                f"(prior_days={row.get('prior_memory_days')!r} "
                f"expected={exp.expected_prior_memory_days}, "
                f"c_f={row.get('c_f_mean')!r} expected={exp.expected_c_f_mean!r}, "
                f"z_f={row.get('z_f')!r} expected={exp.expected_z_f!r})",
            )
    return acc


def _bars_frame_issue(bars: pl.DataFrame) -> AuditIssue | None:
    missing = missing_columns(bars.columns, _BAR_REQUIRED)
    if missing:
        return issue(
            "raw_bars_missing_columns",
            "error",
            len(missing),
            f"silver bars passed to panel audit are missing columns: {missing}",
        )
    problems = _bar_dtype_problems(bars)
    if problems:
        return issue(
            "raw_bars_schema_mismatch",
            "error",
            len(problems),
            "silver bars passed to panel audit have unexpected dtypes: " + ", ".join(problems),
        )
    return None


def _bar_mismatch_issues(acc: MismatchTally) -> list[AuditIssue]:
    specs = (
        (
            "n_bars_bad",
            "raw_bars_n_bars_mismatch",
            "panel n_bars differs from silver bar count per session",
        ),
        (
            "complete_bad",
            "raw_bars_session_complete_mismatch",
            "panel session_complete differs from complete 5m grid recomputed from silver bars",
        ),
        (
            "target_bad",
            "raw_bars_rv_target_mismatch",
            "panel rv target differs from RV recomputed directly from silver bars",
        ),
        (
            "bns_bad",
            "raw_bars_bns_mismatch",
            "panel BV/TQ/Z/C/J differ from recomputed BNS decomposition of silver bars",
        ),
        (
            "return_bad",
            "raw_bars_daily_return_mismatch",
            "panel daily_return differs from raw close-to-close return / adjacency rule",
        ),
        (
            "memory_bad",
            "raw_bars_memory_kernel_mismatch",
            "panel decayed memory kernels/Studentized leverage differ from "
            "NormalizedDecayMonoid recurrence over raw silver bars",
        ),
    )
    issues: list[AuditIssue] = []
    for key, code, detail in specs:
        emit(issues, code, acc.counts.get(key, 0), detail, examples=acc.examples.get(key))
    return issues


def audit_panel_against_bars(
    panel: pl.DataFrame,
    dates_list: Sequence[dt.date | None],
    bars: pl.DataFrame | None,
    *,
    fast_half_life: float = DEFAULT_FAST_HALF_LIFE,
    slow_half_life: float = DEFAULT_SLOW_HALF_LIFE,
) -> list[AuditIssue]:
    """Recompute targets/BNS/daily-return from silver bars and compare to panel."""
    if bars is None:
        return []
    frame_issue = _bars_frame_issue(bars)
    if frame_issue is not None:
        return [frame_issue]
    if panel.height == 0:
        return []
    grouped, invalid_rows = _bars_by_session(bars)
    if invalid_rows:
        return [
            issue(
                "raw_bars_invalid_values",
                "error",
                invalid_rows,
                "silver bars contain invalid/null timestamp, price or date values",
            )
        ]
    rows = panel.to_dicts()
    if len(rows) != len(dates_list):
        return [
            issue(
                "raw_bars_panel_dates_mismatch",
                "error",
                1,
                f"panel rows={len(rows)} != dates_list={len(dates_list)}",
            )
        ]
    expectations = _build_bar_expectations(
        rows,
        dates_list,
        grouped,
        fast_half_life=fast_half_life,
        slow_half_life=slow_half_life,
    )
    return _bar_mismatch_issues(_compare_bar_expectations(rows, expectations))
