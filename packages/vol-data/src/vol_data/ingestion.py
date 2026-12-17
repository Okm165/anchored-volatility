"""Generic ingestion orchestration: provider fetch + bronze snapshot sink.

Concrete data sources (synthetic generator, Alpaca/CBOE adapters) live in
:mod:`vol_data.providers` and are injected at the caller's edge.  This module
contains no vendor-specific branching; it only validates the generic request,
delegates to the :class:`DataProvider` protocol, and materializes the returned
:class:`DatasetSnapshot` through the provider-agnostic lake sink.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from vol_core.algebra import Err, Ok, Result

from vol_data.contracts import (
    DataProvider,
    DatasetSnapshot,
    DataSourceError,
    IngestRequest,
    SourceMetadata,
)
from vol_data.lake import BronzeLayout, default_bronze_layout, write_bronze_snapshot

if TYPE_CHECKING:
    from pathlib import Path


def ingest_dataset(
    root: Path,
    provider: DataProvider,
    request: IngestRequest,
    *,
    layout: BronzeLayout | None = None,
) -> Result[SourceMetadata, DataSourceError]:
    """Fetch a provider snapshot and materialize it into the bronze lake."""
    try:
        request.validate()
    except ValueError as exc:
        return Err(DataSourceError("request", str(exc)))
    try:
        fetched_raw = cast("object", provider.fetch(request))
    except Exception as exc:
        return Err(
            DataSourceError(
                "provider",
                f"Provider {type(provider).__name__} raised {type(exc).__name__}: {exc}",
            )
        )
    if isinstance(fetched_raw, Err):
        return cast("Err[DataSourceError]", fetched_raw)
    if not isinstance(fetched_raw, Ok):
        return Err(
            DataSourceError(
                "provider",
                f"Provider {type(provider).__name__} returned invalid result type "
                f"{type(fetched_raw).__name__}",
            )
        )
    snapshot_raw: object = cast("Ok[object]", fetched_raw).value
    if not isinstance(snapshot_raw, DatasetSnapshot):
        return Err(
            DataSourceError(
                "provider",
                f"Provider {type(provider).__name__} returned invalid snapshot payload "
                f"{type(snapshot_raw).__name__}",
            )
        )
    snapshot = snapshot_raw
    if snapshot.entity_id != request.entity_id:
        return Err(
            DataSourceError(
                "provider",
                f"Provider snapshot entity_id {snapshot.entity_id!r} does not match "
                f"requested entity_id {request.entity_id!r}",
            )
        )
    try:
        meta = write_bronze_snapshot(
            root,
            snapshot,
            layout=layout or default_bronze_layout(request.entity_id),
        )
    except Exception as exc:
        return Err(DataSourceError("lake_write", f"{type(exc).__name__}: {exc}"))
    return Ok(meta)
