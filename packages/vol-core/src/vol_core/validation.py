"""Small, dependency-free runtime validators shared across packages."""

from __future__ import annotations

import datetime as dt
import math
import numbers
from typing import TYPE_CHECKING, TypeGuard, cast

if TYPE_CHECKING:
    from collections.abc import Iterable


def is_sha256_hex(value: object) -> TypeGuard[str]:
    """Return True for a lowercase 64-hex-character SHA-256 digest string."""
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def missing_columns(columns: Iterable[str], required: Iterable[str]) -> list[str]:
    """Return sorted required column names absent from ``columns``."""
    return sorted(set(required) - set(columns))


def is_strict_int(value: object) -> TypeGuard[int]:
    """Return True for integers while rejecting booleans."""
    return not isinstance(value, bool) and isinstance(value, int)


def is_number(value: object) -> TypeGuard[int | float]:
    """Return True for real numbers (including numpy scalars) while rejecting booleans."""
    return not isinstance(value, bool) and isinstance(value, numbers.Real)


def is_finite_number(value: object) -> TypeGuard[int | float]:
    """Return True for real numbers that convert to a finite binary64 value.

    Rejects booleans and arbitrarily large Python integers whose conversion to
    float would raise ``OverflowError`` instead of producing a finite number.
    """
    if not is_number(value):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def require_int(
    name: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if not is_strict_int(value):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def require_float(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_greater: bool = False,
    strictly_less: bool = False,
) -> float:
    if not is_number(value):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None:
        if strictly_greater and out <= minimum:
            raise ValueError(f"{name} must be > {minimum}, got {out}")
        if not strictly_greater and out < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {out}")
    if maximum is not None:
        if strictly_less and out >= maximum:
            raise ValueError(f"{name} must be < {maximum}, got {out}")
        if not strictly_less and out > maximum:
            raise ValueError(f"{name} must be <= {maximum}, got {out}")
    return out


def is_quantile_pair(value: object, *, open_bounds: bool = False) -> bool:
    return _quantile_pair(value, open_bounds=open_bounds) is not None


def _quantile_pair(value: object, *, open_bounds: bool) -> tuple[float, float] | None:
    if not isinstance(value, tuple):
        return None
    pair = cast("tuple[object, ...]", value)
    if len(pair) != 2:
        return None
    if not (is_finite_number(pair[0]) and is_finite_number(pair[1])):
        return None
    lo, hi = float(pair[0]), float(pair[1])
    if open_bounds:
        if not (0.0 < lo <= hi < 1.0):
            return None
    elif not (0.0 <= lo <= hi <= 1.0):
        return None
    return (lo, hi)


def require_quantile_pair(
    name: str, value: object, *, open_bounds: bool = False
) -> tuple[float, float]:
    if not isinstance(value, tuple):
        raise ValueError(f"{name} must be a 2-tuple (lo, hi), got {value!r}")
    pair = cast("tuple[object, ...]", value)
    if len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple (lo, hi), got {value!r}")
    if not (is_finite_number(pair[0]) and is_finite_number(pair[1])):
        raise ValueError(f"{name} must contain finite numbers, got {value!r}")
    lo, hi = float(pair[0]), float(pair[1])
    valid = (0.0 < lo <= hi < 1.0) if open_bounds else (0.0 <= lo <= hi <= 1.0)
    if not valid:
        bounds = "0 < lo <= hi < 1" if open_bounds else "0 <= lo <= hi <= 1"
        raise ValueError(f"{name} must satisfy {bounds}, got {value!r}")
    return (lo, hi)


def require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}")
    return value


def require_date(name: str, value: object) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    raise TypeError(f"{name} must be a date/datetime, got {type(value).__name__}")


def require_optional_float(name: str, value: object) -> float | None:
    if value is None:
        return None
    if not is_number(value):
        raise TypeError(f"{name} must be numeric or None, got {type(value).__name__}")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite or None, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite or None, got {value!r}")
    return out
