"""Pipeline facade: stable public entrypoints + end-to-end orchestration.

Focused implementation modules:
  * :mod:`vol_eval.config`        — experiment configuration + deterministic JSON
  * :mod:`vol_eval.sources`       — source-selection wrappers over generic providers
  * :mod:`vol_eval.preparation`   — QA gates, gold panel, causal proofs
  * :mod:`vol_eval.folds`         — rolling fold geometry / checkpoint isolation
  * :mod:`vol_eval.walk_forward`  — rolling final cross-attention + anchor training
  * :mod:`vol_eval.evaluation`    — OOF metrics, DM-HLN, MCS, verdict
  * :mod:`vol_eval.audits.post_model` — post-model anomaly audit
  * :mod:`vol_eval.artifacts`     — REFORMS manifest and deterministic artifacts

This module re-exports the stable public API for callers/tests and owns only the
top-level composition seam (:func:`run_end_to_end`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vol_data.lake import bronze_paths as bronze_paths
from vol_models.neural.rocm_runtime import configure_accelerator as configure_accelerator

from vol_eval.artifacts import evaluate_and_write as evaluate_and_write
from vol_eval.audits.post_model import audit_oof_post_model as audit_oof_post_model
from vol_eval.config import MODEL_NAMES as MODEL_NAMES
from vol_eval.config import PipelineError as PipelineError
from vol_eval.config import RunConfig as RunConfig
from vol_eval.config import canonical_json as canonical_json
from vol_eval.evaluation import compute_verdict as compute_verdict
from vol_eval.evaluation import evaluate_oof_split as evaluate_oof_split
from vol_eval.folds import build_rolling_folds as build_rolling_folds
from vol_eval.preparation import load_prepared_for_train as load_prepared_for_train
from vol_eval.preparation import prepare_from_bronze as prepare_from_bronze
from vol_eval.preparation_io import read_source_metadata
from vol_eval.sources import ingest_live_bronze as ingest_live_bronze
from vol_eval.sources import write_synthetic_bronze as write_synthetic_bronze
from vol_eval.walk_forward import run_rolling_walk_forward as run_rolling_walk_forward


def run_end_to_end(
    root: Path,
    cfg: RunConfig,
    *,
    source: str,
    device_index: int = 0,
    prefer_cpu: bool = False,
    do_ingest: bool = True,
) -> dict[str, Any]:
    """Full one-way pipeline: ingest -> prepare/gates -> rolling train -> falsify -> artifacts."""
    root = Path(root).resolve()
    cfg.validate()
    if do_ingest:
        if source == "synthetic":
            source_meta = write_synthetic_bronze(root, cfg)
        elif source == "live":
            source_meta = ingest_live_bronze(root, cfg)
        else:
            raise PipelineError(f"Unknown source {source!r}; expected live or synthetic")
    else:
        loaded_source = read_source_metadata(bronze_paths(root, cfg.entity_id)["source"])
        source_meta = loaded_source or {"source": source}
    accel = configure_accelerator(
        device_index=device_index, deterministic=True, prefer_cpu=prefer_cpu
    )
    prepared = prepare_from_bronze(
        root,
        cfg,
        source=source if do_ingest else str(source_meta.get("source", source)),
    )
    walk = run_rolling_walk_forward(prepared.panel, cfg, accel=accel, root=root)
    summary, out_dir = evaluate_and_write(
        root=root, cfg=cfg, accel=accel, source_meta=source_meta, prepared=prepared, walk=walk
    )
    summary["artifact_dir_abs"] = str(out_dir)
    summary["accelerator"] = accel.to_dict()
    summary["coverage"] = prepared.coverage
    return summary
