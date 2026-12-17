"""Rolling-fold isolation audit: temporal ordering, geometry and checkpoint usage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
from vol_core.validation import is_strict_int
from vol_core.values import hashable_key, parse_iso_date
from vol_models.neural.text_config import MAX_CHRONO_CHECKPOINT_YEAR

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class _FoldGeometry:
    window_days: int
    embargo_days: int
    val_days: int
    refit_step: int | None = None


def _index_array(raw: object) -> npt.NDArray[np.int64] | None:
    if not isinstance(raw, (list, tuple)):
        return None
    items = cast("list[object] | tuple[object, ...]", raw)
    if any(not is_strict_int(x) for x in items):
        return None
    return np.asarray(items, dtype=np.int64)


def _audit_test_years(f: Mapping[str, Any], fid: object, issues: list[str]) -> list[int]:
    raw_years: object = f.get("test_years", [])
    if not isinstance(raw_years, (list, tuple)):
        issues.append(f"fold {fid}: test_years is not a list")
        return []
    years: set[int] = set()
    bad = 0
    for value in cast("list[object] | tuple[object, ...]", raw_years):
        parsed = parse_iso_date(value)
        if parsed is None:
            bad += 1
        else:
            years.add(parsed.year)
    if bad:
        issues.append(f"fold {fid}: test_years contains invalid date entries")
    if not years:
        issues.append(f"fold {fid}: test_years is empty")
    return sorted(years)


def _parse_fold_indices(
    f: Mapping[str, Any], fid: object, issues: list[str]
) -> dict[str, npt.NDArray[np.int64]] | None:
    arrays: dict[str, npt.NDArray[np.int64]] = {}
    for key in ("train_idx", "embargo_idx", "val_idx", "test_idx"):
        raw = f.get(key)
        arr = _index_array(raw)
        if arr is None:
            if key == "embargo_idx" and raw is None:
                issues.append(f"fold {fid}: missing embargo_idx")
            elif raw is None:
                issues.append(f"fold {fid}: missing {key}")
            else:
                issues.append(f"fold {fid}: {key} must be an integer list")
            return None
        arrays[key] = arr
    if arrays["train_idx"].size == 0 or arrays["val_idx"].size == 0 or arrays["test_idx"].size == 0:
        issues.append(f"fold {fid}: empty train/val/test split")
        return None
    return arrays


def _audit_fold_bounds(
    f: Mapping[str, Any],
    fid: object,
    train: np.ndarray,
    test: np.ndarray,
    issues: list[str],
) -> None:
    if "window_start" in f:
        ws = f.get("window_start")
        if not is_strict_int(ws) or ws != int(train.min()):
            issues.append(f"fold {fid}: window_start {ws!r} != train start {int(train.min())}")
    if "window_end" in f:
        we = f.get("window_end")
        if not is_strict_int(we) or we != int(test.min()):
            issues.append(f"fold {fid}: window_end {we!r} != test start {int(test.min())}")
    if "test_start" in f:
        ts = f.get("test_start")
        if not is_strict_int(ts) or ts != int(test.min()):
            issues.append(f"fold {fid}: test_start {ts!r} != test_idx[0] {int(test.min())}")
    if "test_end" in f:
        te_end = f.get("test_end")
        if not is_strict_int(te_end) or te_end != int(test.max()) + 1:
            issues.append(
                f"fold {fid}: test_end {te_end!r} != test_idx[-1]+1 {int(test.max()) + 1}"
            )
    if "test_years" in f and isinstance(f.get("test_years"), (list, tuple)):
        raw_years = f["test_years"]
        if raw_years and len(raw_years) not in (1, test.size):
            issues.append(
                f"fold {fid}: test_years length {len(raw_years)} != test_idx length {test.size}"
            )


def _audit_fold_sizes(
    fid: object,
    train: np.ndarray,
    embargo: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    geometry: _FoldGeometry,
    issues: list[str],
) -> None:
    if len(train) + len(embargo) + len(val) != geometry.window_days:
        issues.append(
            f"fold {fid}: window pieces {len(train)}+{len(embargo)}+{len(val)} "
            f"!= window_days={geometry.window_days}"
        )
    if embargo.size != geometry.embargo_days:
        issues.append(f"fold {fid}: embargo length {embargo.size} != {geometry.embargo_days}")
    if val.size != geometry.val_days:
        issues.append(f"fold {fid}: val length {val.size} != {geometry.val_days}")
    if np.any(train < 0) or np.any(embargo < 0) or np.any(val < 0) or np.any(test < 0):
        issues.append(f"fold {fid}: negative split index")


def _audit_fold_order(
    fid: object,
    train: np.ndarray,
    embargo: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    issues: list[str],
) -> None:
    if embargo.size > 0:
        if not (train.max() < embargo.min() and embargo.max() < val.min()):
            issues.append(f"fold {fid}: train/embargo/val ordering violated")
    elif not train.max() < val.min():
        issues.append(f"fold {fid}: train/val ordering violated")
    if not val.max() < test.min():
        issues.append(f"fold {fid}: test block overlaps or precedes validation window")
    if test.min() - val.max() != 1:
        issues.append(f"fold {fid}: test block is not immediately after rolling window")
    pieces = np.concatenate([train, embargo, val])
    if pieces.size and (
        not np.array_equal(pieces, np.arange(int(pieces.min()), int(pieces.max()) + 1))
    ):
        issues.append(f"fold {fid}: rolling window pieces are not contiguous")


def _audit_fold_geometry(
    f: Mapping[str, Any],
    fid: object,
    arrays: Mapping[str, np.ndarray],
    geometry: _FoldGeometry,
) -> list[str]:
    issues: list[str] = []
    tr, emb, va, te = (
        arrays["train_idx"],
        arrays["embargo_idx"],
        arrays["val_idx"],
        arrays["test_idx"],
    )
    if geometry.refit_step is not None and te.size > geometry.refit_step:
        issues.append(
            f"fold {fid}: test block length {te.size} exceeds refit_step={geometry.refit_step}"
        )
    for key in ("train_idx", "val_idx", "embargo_idx", "test_idx"):
        arr = arrays[key]
        if arr.size > 0 and not np.array_equal(arr, np.arange(int(arr.min()), int(arr.max()) + 1)):
            issues.append(f"fold {fid}: {key} is not a contiguous index range")
    _audit_fold_bounds(f, fid, tr, te, issues)
    _audit_fold_sizes(fid, tr, emb, va, te, geometry, issues)
    _audit_fold_order(fid, tr, emb, va, te, issues)
    return issues


def _audit_fold_checkpoints(f: Mapping[str, Any], fid: object) -> list[str]:
    issues: list[str] = []
    years = _audit_test_years(f, fid, issues)
    ckpt = f.get("test_checkpoint_year")
    if "test_year" in f and years:
        declared = f.get("test_year")
        if not is_strict_int(declared):
            issues.append(f"fold {fid}: test_year must be an integer, got {declared!r}")
        elif len(years) == 1 and declared != years[0]:
            issues.append(
                f"fold {fid}: test_year {declared} disagrees "
                f"with test_years calendar year {years[0]}"
            )
    if len(years) > 1:
        issues.append(
            f"fold {fid}: test block spans multiple calendar years {years}; checkpoint leakage risk"
        )
    for y in years:
        expected = min(y - 1, MAX_CHRONO_CHECKPOINT_YEAR)
        if ckpt != expected:
            issues.append(f"fold {fid}: test year {y} used checkpoint {ckpt}, expected {expected}")
    return issues


def _audit_single_fold(
    f: object,
    *,
    fallback_id: int,
    geometry: _FoldGeometry,
) -> tuple[list[str], tuple[int, int, Any] | None]:
    if not isinstance(f, Mapping):
        return ([f"fold {fallback_id}: record is not an object"], None)
    fold_map = cast("Mapping[str, Any]", f)
    fid = fold_map.get("fold_id", fallback_id)
    issues: list[str] = []
    arrays = _parse_fold_indices(fold_map, fid, issues)
    if arrays is None:
        return (issues, None)
    issues.extend(_audit_fold_geometry(fold_map, fid, arrays, geometry))
    issues.extend(_audit_fold_checkpoints(fold_map, fid))
    te = arrays["test_idx"]
    return (issues, (int(te.min()), int(te.max()), fid))


def audit_fold_isolation(
    folds: Sequence[object],
    *,
    window_days: int,
    embargo_days: int,
    val_days: int,
    refit_step: int | None = None,
) -> dict[str, Any]:
    """Verify strict temporal ordering and single-checkpoint usage across rolling folds."""
    geometry = _FoldGeometry(
        window_days=window_days,
        embargo_days=embargo_days,
        val_days=val_days,
        refit_step=refit_step,
    )
    issues: list[str] = []
    span_records: list[tuple[int, int, Any]] = []
    seen_fold_ids: set[object] = set()
    duplicate_ids: list[str] = []
    for checked, f in enumerate(folds):
        if isinstance(f, Mapping):
            fold_map = cast("Mapping[str, Any]", f)
            raw_fid = fold_map.get("fold_id", checked)
            fid_key = hashable_key(raw_fid)
            if fid_key in seen_fold_ids:
                duplicate_ids.append(str(raw_fid))
            seen_fold_ids.add(fid_key)
        fold_issues, span = _audit_single_fold(
            cast("object", f),
            fallback_id=checked,
            geometry=geometry,
        )
        issues.extend(fold_issues)
        if span is not None:
            span_records.append(span)
    if duplicate_ids:
        issues.append(f"duplicate fold_id records: {sorted(set(duplicate_ids))[:5]}")
    span_records.sort(key=lambda item: (item[0], item[1]))
    for prev, cur in pairwise(span_records):
        if cur[0] <= prev[1]:
            issues.append(
                f"fold {cur[2]}: test block starts at {cur[0]} "
                f"before previous fold {prev[2]} ends at "
                f"{prev[1]} (overlap/out-of-order)"
            )
    return {
        "passed": len(issues) == 0,
        "folds_checked": len(folds),
        "window_days": window_days,
        "embargo_days": embargo_days,
        "val_days": val_days,
        "refit_step": refit_step,
        "issues": issues,
    }
