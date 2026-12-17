"""Fixed rolling walk-forward fold geometry with calendar-year checkpoint isolation."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import polars as pl
from vol_core.validation import is_strict_int
from vol_models.neural.text_config import chrono_checkpoint_year

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vol_eval.config import RunConfig


def analysis_eligible_panel(panel: pl.DataFrame, *, data_start: str) -> pl.DataFrame:
    """Canonical modeling panel: eligible rows inside the configured recent-data scope."""
    start = dt.date.fromisoformat(data_start)
    return panel.filter(pl.col("model_eligible") & (pl.col("session_date") >= start)).sort(
        "session_date"
    )


@dataclass(frozen=True, slots=True)
class FoldSpec:
    fold_id: int
    split: str
    test_year: int
    ckpt_year: int
    train_idx: tuple[int, ...]
    embargo_idx: tuple[int, ...]
    val_idx: tuple[int, ...]
    test_idx: tuple[int, ...]
    window_start: int
    window_end: int
    test_end: int
    test_dates: tuple[dt.date, ...]


def _empty_fold_meta(n: int, start_date: str, end_date: str) -> dict[str, Any]:
    return {
        "n_eligible": n,
        "first_feasible_index": None,
        "requested_start": start_date,
        "requested_end": end_date,
    }


def _make_fold(
    eligible_dates: Sequence[dt.date],
    *,
    i: int,
    window: int,
    cut: int,
    cfg: RunConfig,
    split: str,
    fid: int,
) -> tuple[FoldSpec, int]:
    year = eligible_dates[i].year
    j = i + 1
    while j < len(eligible_dates) and eligible_dates[j].year == year:
        j += 1
    # Test blocks are split at calendar-year boundaries for checkpoint integrity.
    block_end = min(i + cfg.refit_step, j)
    train_lo = i - window
    train_idx = tuple(range(train_lo, train_lo + cut))
    embargo_idx = tuple(range(train_lo + cut, train_lo + cut + cfg.embargo_days))
    val_idx = tuple(range(train_lo + cut + cfg.embargo_days, i))
    test_idx = tuple(range(i, block_end))
    test_dates = tuple(eligible_dates[k] for k in test_idx)
    fold = FoldSpec(
        fold_id=fid,
        split=split,
        test_year=year,
        ckpt_year=chrono_checkpoint_year(year),
        train_idx=train_idx,
        embargo_idx=embargo_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        window_start=train_lo,
        window_end=i,
        test_end=block_end,
        test_dates=test_dates,
    )
    return fold, block_end


def _fold_meta(
    eligible_dates: Sequence[dt.date],
    folds: list[FoldSpec],
    *,
    split: str,
    start_date: str,
    end_date: str,
    first_eval: int,
    last_eval: int,
    window: int,
    skipped_dates: int,
) -> dict[str, Any]:
    first_feasible = max(first_eval, window)
    feasible = first_feasible <= last_eval
    return {
        "n_eligible": len(eligible_dates),
        "split": split,
        "requested_start": start_date,
        "requested_end": end_date,
        "first_feasible_index": first_feasible if feasible else None,
        "first_feasible_date": str(eligible_dates[first_feasible]) if feasible else None,
        "last_feasible_date": str(eligible_dates[last_eval]),
        "n_folds": len(folds),
        "n_test_rows": sum(len(f.test_idx) for f in folds),
        "skipped_warmup_rows": skipped_dates,
    }


def _is_calendar_date(value: object) -> bool:
    return isinstance(value, dt.date) and not isinstance(value, dt.datetime)


def _validate_fold_request(
    eligible_dates: Sequence[dt.date],
    cfg: RunConfig,
    *,
    start_date: str,
    end_date: str,
    starting_fold_id: int,
    min_train_days: int | None,
) -> tuple[dt.date, dt.date, int]:
    start_d = dt.date.fromisoformat(start_date)
    end_d = dt.date.fromisoformat(end_date)
    if end_d < start_d:
        raise ValueError(f"Inverted requested fold range: {start_d} > {end_d}")
    if not is_strict_int(starting_fold_id):
        raise ValueError(f"starting_fold_id must be an integer, got {starting_fold_id!r}")
    if starting_fold_id < 0:
        raise ValueError(f"starting_fold_id must be >= 0, got {starting_fold_id}")
    for idx, d in enumerate(eligible_dates):
        if not _is_calendar_date(d):
            raise ValueError(
                f"eligible_dates[{idx}] must be a datetime.date, got {type(d).__name__}"
            )
        if idx > 0 and d <= eligible_dates[idx - 1]:
            raise ValueError("eligible_dates must be strictly increasing with unique dates")
    cut = cfg.window_days - cfg.embargo_days - cfg.val_days
    min_train = cfg.min_train_days if min_train_days is None else min_train_days
    if not is_strict_int(min_train) or min_train < 2:
        raise ValueError(f"min_train_days must be an integer >= 2, got {min_train!r}")
    if cut < min_train:
        raise ValueError(
            f"Invalid rolling geometry: window={cfg.window_days} - embargo={cfg.embargo_days} "
            f"- val={cfg.val_days} = train {cut} < min_train {min_train}"
        )
    return (start_d, end_d, cut)


def _make_folds(
    eligible_dates: Sequence[dt.date],
    cfg: RunConfig,
    *,
    split: str,
    i: int,
    last_eval: int,
    window: int,
    cut: int,
    starting_fold_id: int,
) -> list[FoldSpec]:
    n = len(eligible_dates)
    folds: list[FoldSpec] = []
    fid = starting_fold_id
    while i <= last_eval:
        fold, block_end = _make_fold(
            eligible_dates,
            i=i,
            window=window,
            cut=cut,
            cfg=cfg,
            split=split,
            fid=fid,
        )
        # Clamp test blocks to the requested evaluation end date.
        allowed_end = min(block_end, last_eval + 1, n)
        if allowed_end <= i:
            break
        if allowed_end != block_end:
            test_idx = tuple(range(i, allowed_end))
            fold = replace(
                fold,
                test_idx=test_idx,
                test_end=allowed_end,
                test_dates=tuple(eligible_dates[k] for k in test_idx),
            )
        folds.append(fold)
        fid += 1
        i = allowed_end
    return folds


def build_rolling_folds(
    eligible_dates: Sequence[dt.date],
    cfg: RunConfig,
    *,
    split: str,
    start_date: str,
    end_date: str,
    starting_fold_id: int = 0,
    min_train_days: int | None = None,
) -> tuple[list[FoldSpec], dict[str, Any]]:
    """Fixed W-day rolling window, refit every S days, test blocks split at calendar years."""
    cfg.validate()
    start_d, end_d, cut = _validate_fold_request(
        eligible_dates,
        cfg,
        start_date=start_date,
        end_date=end_date,
        starting_fold_id=starting_fold_id,
        min_train_days=min_train_days,
    )
    n = len(eligible_dates)
    window = cfg.window_days
    if n <= window:
        return [], _empty_fold_meta(n, start_date, end_date)
    eval_indices = [i for i, d in enumerate(eligible_dates) if start_d <= d <= end_d]
    if not eval_indices:
        return [], _empty_fold_meta(n, start_date, end_date)
    first_eval, last_eval = eval_indices[0], eval_indices[-1]
    i = max(first_eval, window)
    skipped_dates = 0
    if i > first_eval:
        skipped_dates = sum(1 for k in range(first_eval, min(i, n)) if eligible_dates[k] <= end_d)
    folds = _make_folds(
        eligible_dates,
        cfg,
        split=split,
        i=i,
        last_eval=last_eval,
        window=window,
        cut=cut,
        starting_fold_id=starting_fold_id,
    )
    meta = _fold_meta(
        eligible_dates,
        folds,
        split=split,
        start_date=start_date,
        end_date=end_date,
        first_eval=first_eval,
        last_eval=last_eval,
        window=window,
        skipped_dates=skipped_dates,
    )
    return folds, meta
