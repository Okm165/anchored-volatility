"""Causal per-session target decomposition and path-dependent memory updates."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from vol_core.math_exact import (
    BnsDecomposition,
    NormalizedDecayMonoid,
    NormDecayElem,
    bns_decompose,
)
from vol_core.values import to_utc_ns

from vol_features.panel_schema import PanelConfig, TargetOutcome

if TYPE_CHECKING:
    import polars as pl

_BAR_STEP_NS = 300 * 1_000_000_000


def assemble_session_bars(
    bars: pl.DataFrame,
) -> dict[dt.date, tuple[list[int], np.ndarray, np.ndarray, list[int]]]:
    """Group sorted regular-session bars by ET session date."""
    grouped: dict[dt.date, tuple[list[int], list[float], list[float], list[int]]] = {}
    if bars.height == 0:
        return {}
    df = bars.sort(["session_date", "ts_utc"])
    for row in df.iter_rows(named=True):
        d = row["session_date"]
        ts_ns = to_utc_ns(row["ts_utc"])
        if d not in grouped:
            grouped[d] = ([], [], [], [])
        ts_list, opens, closes, vols = grouped[d]
        ts_list.append(ts_ns)
        opens.append(float(row["open"]))
        closes.append(float(row["close"]))
        vols.append(int(row["volume"]))
    out: dict[dt.date, tuple[list[int], np.ndarray, np.ndarray, list[int]]] = {}
    for d, (ts_list, opens, closes, vols) in grouped.items():
        out[d] = (
            ts_list,
            np.asarray(opens, dtype=np.float64),
            np.asarray(closes, dtype=np.float64),
            vols,
        )
    return out


def session_is_complete(
    session_row: dict[str, object],
    ts_list: list[int],
    expected_bars: int,
) -> bool:
    if len(ts_list) != expected_bars:
        return False
    open_dt = session_row["open_utc"]
    if not isinstance(open_dt, dt.datetime):
        return False
    open_ns = to_utc_ns(open_dt)
    return all(ts == open_ns + j * _BAR_STEP_NS for j, ts in enumerate(ts_list))


@dataclass
class MemoryState:
    ndm: NormalizedDecayMonoid
    c_f: NormDecayElem
    c_s: NormDecayElem
    j_f: NormDecayElem
    r_f: NormDecayElem
    r_s: NormDecayElem
    memory_days: int = 0
    prev_complete_close: float | None = None
    prev_complete_idx: int | None = None


def make_memory_state() -> MemoryState:
    ndm = NormalizedDecayMonoid()
    return MemoryState(
        ndm=ndm, c_f=ndm.empty, c_s=ndm.empty, j_f=ndm.empty, r_f=ndm.empty, r_s=ndm.empty
    )


def intraday_bns(opens: np.ndarray, closes: np.ndarray) -> BnsDecomposition:
    opens_arr = np.asarray(opens, dtype=np.float64)
    closes_arr = np.asarray(closes, dtype=np.float64)
    if opens_arr.ndim != 1 or closes_arr.ndim != 1 or opens_arr.shape != closes_arr.shape:
        raise ValueError("opens and closes must be equal-length 1-D arrays")
    n_bars = len(closes_arr)
    if n_bars < 3 or np.any(opens_arr <= 0.0) or np.any(closes_arr <= 0.0):
        raise ValueError("non-positive or insufficient bars")
    intraday_rets = np.empty(n_bars, dtype=np.float64)
    intraday_rets[0] = math.log(float(closes_arr[0]) / float(opens_arr[0]))
    intraday_rets[1:] = np.log(closes_arr[1:] / closes_arr[:-1])
    if not np.all(np.isfinite(intraday_rets)):
        raise ValueError("non-finite intraday returns")
    return bns_decompose(intraday_rets)


def update_memory_kernels(
    state: MemoryState, bns: BnsDecomposition, daily_return: float, cfg: PanelConfig
) -> None:
    ndm = state.ndm
    # Compute every updated kernel before committing so a failure cannot leave the
    # path-dependent memory state partially advanced.
    c_f = ndm.combine(state.c_f, ndm.from_regular_obs(bns.continuous, cfg.fast_half_life, 1.0))
    c_s = ndm.combine(state.c_s, ndm.from_regular_obs(bns.continuous, cfg.slow_half_life, 1.0))
    j_f = ndm.combine(state.j_f, ndm.from_regular_obs(bns.jump, cfg.fast_half_life, 1.0))
    r_f = ndm.combine(state.r_f, ndm.from_regular_obs(daily_return, cfg.fast_half_life, 1.0))
    r_s = ndm.combine(state.r_s, ndm.from_regular_obs(daily_return, cfg.slow_half_life, 1.0))
    state.c_f = c_f
    state.c_s = c_s
    state.j_f = j_f
    state.r_f = r_f
    state.r_s = r_s
    state.memory_days += 1


def apply_target_and_update_memory(
    *,
    session_idx: int,
    session_row: dict[str, object],
    session_date: dt.date,
    bars_by_date: dict[dt.date, tuple[list[int], np.ndarray, np.ndarray, list[int]]],
    expected_bars: int,
    is_half_day: bool,
    cfg: PanelConfig,
    state: MemoryState,
) -> TargetOutcome:
    """Compute session-t BNS target and update memory kernels after features are frozen.

    Memory kernels advance only when this complete session immediately follows a
    complete session (producing a one-session close-to-close return), keeping
    return and variance/jump kernel observation indices aligned.  Incomplete
    sessions never update state; complete half-days advance memory even though
    they are excluded from ``target_valid``.
    """
    day_bars = bars_by_date.get(session_date)
    session_complete = False
    rv: float | None = None
    bv: float | None = None
    tq: float | None = None
    bns_z_stat: float | None = None
    c_cont: float | None = None
    j_jump: float | None = None
    daily_return: float | None = None
    if day_bars is not None:
        ts_list, opens, closes, _vols = day_bars
        session_complete = session_is_complete(session_row, ts_list, expected_bars)
        if session_complete:
            try:
                bns = intraday_bns(opens, closes)
                rv, bv, tq = bns.rv, bns.bv, bns.tq
                bns_z_stat, c_cont, j_jump = bns.z_stat, bns.continuous, bns.jump
                close_last = float(closes[-1])
                if (
                    state.prev_complete_idx == session_idx - 1
                    and state.prev_complete_close is not None
                    and state.prev_complete_close > 0.0
                ):
                    cand_ret = math.log(close_last / state.prev_complete_close)
                    if math.isfinite(cand_ret):
                        daily_return = cand_ret
                if daily_return is not None:
                    update_memory_kernels(state, bns, daily_return, cfg)
                state.prev_complete_close = close_last
                state.prev_complete_idx = session_idx
            except (ValueError, FloatingPointError):
                session_complete = False
                rv = bv = tq = bns_z_stat = c_cont = j_jump = daily_return = None
    target_valid = (
        session_complete
        and not is_half_day
        and expected_bars == 78
        and rv is not None
        and math.isfinite(rv)
        and rv > 0.0
    )
    return TargetOutcome(
        n_bars=len(day_bars[0]) if day_bars is not None else 0,
        session_complete=session_complete,
        target_valid=target_valid,
        rv=rv,
        bv=bv,
        tq=tq,
        bns_z_stat=bns_z_stat,
        c_cont=c_cont,
        j_jump=j_jump,
        daily_return=daily_return,
    )
