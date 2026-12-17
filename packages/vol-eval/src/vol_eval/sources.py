"""Source-selection boundary: thin wrappers over generic provider ingestion."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from vol_core.result import Err
from vol_data.adapters import (
    AlpacaBarsAdapter,
    AlpacaNewsAdapter,
    CboeAdapter,
)
from vol_data.adapters import AlpacaCredentials as AlpacaCredentials
from vol_data.contracts import IngestRequest
from vol_data.ingestion import ingest_dataset
from vol_data.lake import default_bronze_layout
from vol_data.providers import AlpacaCboeDataProvider, SyntheticDataProvider

from vol_eval.config import CredentialsError, PipelineError, RunConfig

if TYPE_CHECKING:
    from pathlib import Path

    from vol_data.contracts import DataProvider


def _request(cfg: RunConfig, *, start: str, end: str, synthetic: bool = False) -> IngestRequest:
    request = IngestRequest(
        entity_id=cfg.entity_id,
        start_date=dt.date.fromisoformat(start),
        end_date=dt.date.fromisoformat(end),
    )
    if not synthetic:
        return request
    return replace(
        request,
        synthetic_seed=cfg.synthetic_seed,
        max_articles_per_day=cfg.max_articles_per_day_synthetic,
    )


def _ingest(
    root: Path, cfg: RunConfig, provider: DataProvider, request: IngestRequest
) -> dict[str, Any]:
    res = ingest_dataset(
        root,
        provider,
        request,
        layout=default_bronze_layout(cfg.entity_id),
    )
    if isinstance(res, Err):
        raise PipelineError(str(res.error))
    return cast("dict[str, Any]", res.value)


def write_synthetic_bronze(root: Path, cfg: RunConfig) -> dict[str, Any]:
    """Materialize the deterministic synthetic snapshot through the generic provider path."""
    cfg.validate()
    request = _request(cfg, start=cfg.synthetic_start, end=cfg.synthetic_end, synthetic=True)
    return _ingest(root, cfg, SyntheticDataProvider(), request)


def ingest_live_bronze(root: Path, cfg: RunConfig) -> dict[str, Any]:
    """Fetch live primary pillars through injected last-mile adapters + generic sink."""
    cfg.validate()
    cred_res = AlpacaCredentials.from_env()
    if isinstance(cred_res, Err):
        raise CredentialsError(cred_res.error.message)
    creds = cred_res.value
    provider = AlpacaCboeDataProvider(
        credentials=creds,
        bars_adapter=AlpacaBarsAdapter(credentials=creds),
        news_adapter=AlpacaNewsAdapter(credentials=creds),
        volatility_adapter=CboeAdapter(),
    )
    request = _request(cfg, start=cfg.live_start, end=cfg.live_end)
    return _ingest(root, cfg, provider, request)
