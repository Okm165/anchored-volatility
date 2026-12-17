"""Pure scalar coercion/validation and deterministic JSON/time helpers shared across packages."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np

from vol_core.validation import is_number, is_strict_int

_EPOCH_UTC = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


def coerce_date(value: object) -> dt.date | None:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return None


def parse_iso_date(value: object) -> dt.date | None:
    """Parse a date/datetime or leading ISO-8601 date prefix, returning None if invalid."""
    parsed = coerce_date(value)
    if parsed is not None:
        return parsed
    if not isinstance(value, str):
        return None
    try:
        return dt.date.fromisoformat(value[:10])
    except ValueError:
        return None


def coerce_utc_datetime(value: object) -> dt.datetime | None:
    if isinstance(value, dt.datetime) and value.tzinfo is not None:
        return value.astimezone(dt.UTC)
    return None


def coerce_finite_float(value: object) -> float | None:
    if not is_number(value):
        return None
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def coerce_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, np.integer):
        return value.item()
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def to_utc_ns(value: dt.datetime) -> int:
    """Exact integer UTC nanoseconds since Unix epoch (no float timestamp loss)."""
    if value.tzinfo is None:
        raise ValueError(f"Naive datetime is not allowed: {value!r}")
    delta = value.astimezone(dt.UTC) - _EPOCH_UTC
    seconds = delta.days * 86400 + delta.seconds
    return seconds * 1_000_000_000 + delta.microseconds * 1_000


def from_utc_ns(ns: int) -> dt.datetime:
    """Inverse of :func:`to_utc_ns` with microsecond precision."""
    if not is_strict_int(ns):
        raise ValueError(f"UTC nanoseconds must be an integer, got {ns!r}")
    seconds, rem_ns = divmod(ns, 1_000_000_000)
    return _EPOCH_UTC + dt.timedelta(seconds=seconds, microseconds=rem_ns // 1_000)


def hashable_key(value: object) -> object:
    """Map unhashable identifiers to a deterministic hashable surrogate."""
    try:
        hash(value)
    except TypeError:
        return ("unhashable", repr(value))
    return value


def _json_compatible(obj: Any, *, reject_nonfinite: bool) -> Any:
    if isinstance(obj, dict):
        mapping = cast("dict[object, object]", obj)
        return {
            str(k): _json_compatible(v, reject_nonfinite=reject_nonfinite)
            for k, v in mapping.items()
        }
    if isinstance(obj, (set, frozenset)):
        items = cast("set[object] | frozenset[object]", obj)
        normalized = [_json_compatible(v, reject_nonfinite=reject_nonfinite) for v in items]
        return sorted(
            normalized,
            key=lambda item: json.dumps(
                item, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ),
        )
    if isinstance(obj, (list, tuple)):
        sequence = cast("list[object] | tuple[object, ...]", obj)
        return [_json_compatible(v, reject_nonfinite=reject_nonfinite) for v in sequence]
    if isinstance(obj, np.generic):
        return _json_compatible(obj.item(), reject_nonfinite=reject_nonfinite)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            if reject_nonfinite:
                raise ValueError(f"Non-finite float is not allowed in canonical JSON: {obj!r}")
            return None
        return obj
    if isinstance(obj, np.ndarray):
        return _json_compatible(obj.tolist(), reject_nonfinite=reject_nonfinite)
    if isinstance(obj, (dt.datetime, dt.date, Path)):
        return str(obj)
    return obj


def json_safe(obj: Any) -> Any:
    """Recursively convert values to JSON primitives (NaN/Inf -> None; sets canonicalized)."""
    return _json_compatible(obj, reject_nonfinite=False)


def canonical_json(obj: Any) -> str:
    """Deterministic compact JSON for hashing; rejects non-finite numbers.

    Sets and frozensets are sorted by their canonical serialized element form,
    so hashes never depend on hash-table iteration order.
    """
    return json.dumps(
        _json_compatible(obj, reject_nonfinite=True),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
