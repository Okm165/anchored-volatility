"""Shared audit result types and generic finding/frame helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
import polars as pl
from vol_core.values import coerce_finite_float, coerce_int

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vol_core.audit import AuditIssueDict

SPLIT_NAMES: tuple[str, str] = ("dev", "lockbox")


def fold_record_split(value: object) -> str | None:
    """Return a fold-record mapping's split name, or ``None`` for non-mapping rows."""
    if not isinstance(value, Mapping):
        return None
    return str(cast("Mapping[str, Any]", value).get("split"))


class PanelAuditResult(TypedDict):
    passed: bool
    issues: list[AuditIssueDict]
    stats: dict[str, Any]


class TrainingAuditResult(TypedDict):
    passed: bool
    n_seed_runs: int
    issues: list[AuditIssueDict]
    summary: dict[str, Any]


class SeedVarianceResult(TypedDict):
    n_seeds: int
    n_obs: int
    mean_seed_cv: float
    median_seed_cv: float
    p99_seed_cv: float
    max_seed_cv: float
    anomalies: list[str]


class PostModelAuditResult(TypedDict):
    passed: bool
    issues: list[AuditIssueDict]
    n_issues: int
    n_errors: int
    n_warnings: int


@dataclass(slots=True)
class MismatchTally:
    """Accumulates per-code mismatch counts and up to five example labels."""

    counts: dict[str, int] = field(default_factory=dict)
    examples: dict[str, list[str]] = field(default_factory=dict)

    def add(self, code: str, example: str) -> None:
        self.counts[code] = self.counts.get(code, 0) + 1
        bucket = self.examples.setdefault(code, [])
        if len(bucket) < 5:
            bucket.append(example)


def safe_int(value: object, default: int = 0) -> int:
    parsed = coerce_int(value)
    return default if parsed is None else parsed


def string_list(value: object) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    items = cast("list[object] | tuple[object, ...]", value)
    return [str(x) for x in items]


def strict_string_list(value: object, *, allow_tuple: bool = True) -> list[str] | None:
    """Return a list of strings iff the value is a list/tuple containing only strings."""
    allowed = (list, tuple) if allow_tuple else (list,)
    if not isinstance(value, allowed):
        return None
    items = cast("list[object] | tuple[object, ...]", value)
    if any(not isinstance(x, str) for x in items):
        return None
    return [cast("str", x) for x in items]


def missing_keys(mapping: Mapping[str, Any], keys: Iterable[str]) -> list[str]:
    return [key for key in keys if key not in mapping]


def non_bool_keys(mapping: Mapping[str, Any], keys: Iterable[str]) -> list[str]:
    return [key for key in keys if key in mapping and not isinstance(mapping[key], bool)]


def numeric_float_array(
    frame: pl.DataFrame, col: str, *, null_as_nan: bool = False
) -> np.ndarray | None:
    """Return float64 values for a numeric column, or ``None`` for malformed dtypes."""
    dtype = frame.schema.get(col)
    if dtype == pl.Null:
        return np.full(frame.height, np.nan, dtype=np.float64) if null_as_nan else None
    if not (isinstance(dtype, pl.DataType) and dtype.is_numeric()):
        return None
    try:
        return frame.get_column(col).to_numpy().astype(np.float64)
    except (TypeError, ValueError, OverflowError):
        return None


def split_frames(oof: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Split an OOF frame by valid string split labels; empty mapping when schema is unusable."""
    if "split" not in oof.columns or oof.schema.get("split") != pl.String:
        return {}
    return {name: oof.filter(pl.col("split") == name) for name in SPLIT_NAMES}


def approx_equal(
    got: object, expected: float | None, *, rel_tol: float = 1e-09, abs_tol: float = 1e-12
) -> bool:
    if expected is None:
        return got is None
    got_val = coerce_finite_float(got)
    if got_val is None:
        return False
    return math.isclose(got_val, expected, rel_tol=rel_tol, abs_tol=abs_tol)
