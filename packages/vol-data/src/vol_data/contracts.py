"""Provider-independent ingestion contracts (no vendor SDK imports at module load)."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NotRequired, Protocol, TypedDict, cast

from vol_core.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl
    from vol_core.algebra import Result


class SourceMetadata(TypedDict):
    """Serializable bronze source metadata shared by every provider."""

    source: str
    entity_id: NotRequired[str]
    start: NotRequired[str]
    end: NotRequired[str]
    effective_end_utc: NotRequired[str]
    news_requested_start_utc: NotRequired[str]
    news_effective_start_utc: NotRequired[str | None]
    news_effective_end_utc: NotRequired[str]
    news_history_gap: NotRequired[bool]
    synthetic_seed: NotRequired[int]
    n_bars: NotRequired[int]
    n_news: NotRequired[int]
    n_sessions: NotRequired[int]
    n_cboe: NotRequired[int]
    note: NotRequired[str]


_ENTITY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_entity_id(entity_id: object) -> None:
    """Reject empty/unsafe instrument ids that could escape lake path components."""
    if not isinstance(entity_id, str) or not entity_id.strip():
        raise ValueError("entity_id must be non-empty")
    if (
        entity_id != entity_id.strip()
        or ".." in entity_id
        or not _ENTITY_ID_RE.fullmatch(entity_id)
    ):
        raise ValueError(
            "entity_id must be a safe identifier (letters, digits, '.', '_', '-'; "
            f"no path separators or '..'), got {entity_id!r}"
        )


@dataclass(frozen=True, slots=True)
class DataSourceError:
    source: str
    message: str
    retryable: bool = False

    def __str__(self) -> str:
        return f"[{self.source}] {self.message}"


@dataclass(frozen=True, slots=True)
class IngestRequest:
    """Provider-independent ingestion request for one instrument."""

    entity_id: str
    start_date: dt.date
    end_date: dt.date
    synthetic_seed: int = 20261215
    max_articles_per_day: int = 10

    def validate(self) -> None:
        validate_entity_id(self.entity_id)
        for name, value in (("start_date", self.start_date), ("end_date", self.end_date)):
            _validate_date_field(name, value)
        if self.end_date < self.start_date:
            raise ValueError(f"end_date {self.end_date} precedes start_date {self.start_date}")
        require_int("synthetic_seed", self.synthetic_seed, minimum=0)
        require_int("max_articles_per_day", self.max_articles_per_day, minimum=2)


def _validate_date_field(name: str, value: object) -> None:
    if not isinstance(value, dt.date) or isinstance(value, dt.datetime):
        raise ValueError(f"{name} must be a datetime.date, got {value!r}")


@dataclass(frozen=True)
class DatasetSnapshot:
    """Canonical, source-independent bronze snapshot produced by any data provider."""

    entity_id: str
    bars: pl.DataFrame
    news: pl.DataFrame
    volatility: pl.DataFrame
    raw_files: Mapping[str, bytes] = field(default_factory=lambda: cast("Mapping[str, bytes]", {}))
    source_meta: Mapping[str, Any] = field(default_factory=lambda: cast("Mapping[str, Any]", {}))


class DataProvider(Protocol):
    @property
    def name(self) -> str: ...

    def fetch(self, request: IngestRequest) -> Result[DatasetSnapshot, DataSourceError]: ...
