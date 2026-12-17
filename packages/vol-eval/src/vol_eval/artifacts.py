"""Evaluation artifacts: split evaluation, REFORMS manifest assembly and deterministic IO."""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
from vol_core.values import json_safe
from vol_data.io import (
    LakePaths,
    sha256_file,
    validate_relative_posix_path,
    write_json_atomic,
    write_parquet_atomic,
)

from vol_eval.audits import audit_training_diagnostics
from vol_eval.audits.post_model import audit_oof_post_model
from vol_eval.config import MODEL_NAMES, PipelineError, RunConfig
from vol_eval.evaluation import (
    compute_verdict,
    evaluate_oof_split,
    strip_split_eval_for_json,
)
from vol_eval.fold_audit import audit_fold_isolation
from vol_eval.losses import patton_qlike
from vol_eval.reforms import build_reforms_manifest

if TYPE_CHECKING:
    from pathlib import Path

    from vol_models.neural.rocm_runtime import AcceleratorContext

    from vol_eval.audits.common import PostModelAuditResult, TrainingAuditResult
    from vol_eval.preparation import PreparedArtifacts
    from vol_eval.walk_forward import WalkForwardResult


def _loss_rows(oof: pl.DataFrame) -> list[dict[str, Any]]:
    loss_rows: list[dict[str, Any]] = []
    for split_name in ("dev", "lockbox"):
        sub = oof.filter(pl.col("split") == split_name).sort("session_date")
        if sub.height == 0:
            continue
        dates = [str(d) for d in sub.get_column("session_date").to_list()]
        y = sub.get_column("y_rv").to_numpy().astype(np.float64)
        preds = {
            m: sub.get_column(f"pred_{m}").to_numpy().astype(np.float64)
            for m in MODEL_NAMES
            if f"pred_{m}" in sub.columns
        }
        losses: dict[str, np.ndarray] = {}
        for model, arr in preds.items():
            valid = np.isfinite(arr) & (arr > 0.0)
            vals = np.full(sub.height, np.nan, dtype=np.float64)
            if np.any(valid):
                vals[valid] = patton_qlike(y[valid], arr[valid])
            losses[model] = vals
        for i in range(sub.height):
            row: dict[str, Any] = {
                "split": split_name,
                "session_date": dates[i],
                "y_rv": float(y[i]),
            }
            for model, arr in preds.items():
                row[f"pred_{model}"] = float(arr[i])
                loss_val = float(losses[model][i])
                row[f"loss_{model}"] = loss_val if math.isfinite(loss_val) else None
            loss_rows.append(row)
    return loss_rows


def _write_tables(out_dir: Path, oof: pl.DataFrame) -> None:
    write_parquet_atomic(
        oof,
        out_dir / "oof_predictions.parquet",
        sort_by=["split", "session_date"],
        row_group_size=100000,
    )
    loss_rows = _loss_rows(oof)
    if loss_rows:
        write_parquet_atomic(
            pl.DataFrame(loss_rows),
            out_dir / "oof_losses.parquet",
            sort_by=["split", "session_date"],
            row_group_size=100000,
        )


def _write_reports(
    out_dir: Path,
    *,
    cfg: RunConfig,
    verdict: Mapping[str, Any],
    dev_eval: Mapping[str, Any],
    lockbox_eval: Mapping[str, Any],
    training_audit: Mapping[str, Any],
    post_model_audit: Mapping[str, Any],
    fold_isolation: Mapping[str, Any],
    pre_model_audit: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    write_json_atomic(out_dir / "config.json", json_safe(cfg.to_dict()))
    write_json_atomic(out_dir / "reforms_manifest.json", json_safe(manifest))
    write_json_atomic(out_dir / "verdict.json", json_safe(verdict))
    write_json_atomic(
        out_dir / "diagnostics.json",
        json_safe(
            {
                "pre_model": pre_model_audit,
                "training_audit": training_audit,
                "post_model_audit": post_model_audit,
                "fold_isolation": fold_isolation,
                "dev": strip_split_eval_for_json(dev_eval),
                "lockbox": strip_split_eval_for_json(lockbox_eval),
            }
        ),
    )


def _write_artifact_manifest(
    root: Path, out_dir: Path, manifest: Mapping[str, Any], verdict: Mapping[str, Any]
) -> None:
    artifact_hashes = {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    write_json_atomic(
        out_dir / "artifact_manifest.json",
        json_safe({"run_id": manifest["run_id"], "files": artifact_hashes}),
    )
    global_manifest_path = LakePaths(root).artifacts / "sha256sums.json"
    existing_global: dict[str, str] = {}
    if global_manifest_path.exists():
        try:
            loaded_global = json.loads(global_manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_global, dict):
                existing_global = {
                    k: cast("str", v)
                    for k, v in cast("dict[object, object]", loaded_global).items()
                    if isinstance(k, str)
                }
        except Exception as exc:
            raise PipelineError(f"Cannot read artifacts SHA-256 manifest: {exc}") from exc
    run_prefix = str(out_dir.relative_to(root)).rstrip("/") + "/"
    existing_global = {k: v for k, v in existing_global.items() if not k.startswith(run_prefix)}
    existing_global.update(artifact_hashes)
    write_json_atomic(
        global_manifest_path,
        json_safe(dict(sorted(existing_global.items()))),
    )
    write_json_atomic(
        LakePaths(root).artifacts / "latest.json",
        json_safe(
            {
                "run_id": manifest["run_id"],
                "artifact_dir": str(out_dir.relative_to(root)),
                "verdict": verdict.get("verdict"),
                "manifest_sha256": manifest.get("manifest_sha256"),
            }
        ),
    )


def write_artifacts(
    *,
    root: Path,
    manifest: Mapping[str, Any],
    oof: pl.DataFrame,
    fold_records: list[dict[str, Any]],
    seed_diagnostics: list[dict[str, Any]],
    training_audit: Mapping[str, Any],
    post_model_audit: Mapping[str, Any],
    fold_isolation: Mapping[str, Any],
    dev_eval: Mapping[str, Any],
    lockbox_eval: Mapping[str, Any],
    verdict: Mapping[str, Any],
    cfg: RunConfig,
    pre_model_audit: Mapping[str, Any] | None = None,
) -> Path:
    run_id = validate_relative_posix_path(manifest["run_id"], label="run_id")
    out_dir = LakePaths(root).artifacts / run_id
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_tables(out_dir, oof)
    _write_reports(
        out_dir,
        cfg=cfg,
        verdict=verdict,
        dev_eval=dev_eval,
        lockbox_eval=lockbox_eval,
        training_audit=training_audit,
        post_model_audit=post_model_audit,
        fold_isolation=fold_isolation,
        pre_model_audit=pre_model_audit or {},
        manifest=manifest,
    )
    write_json_atomic(out_dir / "training_diagnostics.json", json_safe(seed_diagnostics))
    write_json_atomic(out_dir / "fold_records.json", json_safe(fold_records))
    _write_artifact_manifest(root, out_dir, manifest, verdict)
    return out_dir


@dataclass(frozen=True, slots=True)
class _SplitEvaluationBundle:
    dev_eval: dict[str, Any]
    lockbox_eval: dict[str, Any]
    verdict: dict[str, Any]
    training_audit: TrainingAuditResult
    post_model_audit: PostModelAuditResult
    fold_isolation: dict[str, Any]


def _run_split_evaluations(walk: WalkForwardResult, cfg: RunConfig) -> _SplitEvaluationBundle:
    dev_oof = walk.oof.filter(pl.col("split") == "dev")
    lock_oof = walk.oof.filter(pl.col("split") == "lockbox")
    dev_eval = evaluate_oof_split(dev_oof, cfg)
    lockbox_eval = evaluate_oof_split(lock_oof, cfg)
    verdict = compute_verdict(dev_eval, lockbox_eval)
    net_seeds = tuple(cfg.seeds)
    training_audit = audit_training_diagnostics(
        walk.seed_diagnostics,
        expected_seeds_per_fold=len(net_seeds),
        expected_seeds=net_seeds,
        expected_fold_ids=[r["fold_id"] for r in walk.fold_records],
    )
    post_model_audit = audit_oof_post_model(
        walk.oof,
        dev_eval,
        lockbox_eval,
        training_audit,
        verdict,
        eta_half_width=cfg.eta_half_width,
        expected_seeds=cfg.seeds,
        dev_period=(cfg.dev_start, cfg.dev_end),
        lockbox_period=(cfg.lockbox_start, cfg.lockbox_end),
        fold_records=walk.fold_records,
        calm_degradation_max=cfg.calm_degradation_max,
        mcs_config=cfg.mcs_config,
        dm_alpha=cfg.dm_alpha,
        dm_horizon=cfg.dm_horizon,
    )
    fold_isolation = audit_fold_isolation(
        walk.fold_records,
        window_days=cfg.window_days,
        embargo_days=cfg.embargo_days,
        val_days=cfg.val_days,
        refit_step=cfg.refit_step,
    )
    if not fold_isolation["passed"]:
        raise PipelineError(
            f"Fold isolation/checkpoint audit failed: {fold_isolation['issues'][:5]}"
        )
    if not training_audit.get("passed", False):
        errs = [i for i in training_audit.get("issues", []) if i.get("severity") == "error"]
        raise PipelineError(f"Training diagnostics audit failed: {errs[:5]}")
    if not post_model_audit.get("passed", False):
        errs = [i for i in post_model_audit.get("issues", []) if i.get("severity") == "error"]
        raise PipelineError(f"Post-model anomaly audit failed: {errs[:5]}")
    return _SplitEvaluationBundle(
        dev_eval=dev_eval,
        lockbox_eval=lockbox_eval,
        verdict=verdict,
        training_audit=training_audit,
        post_model_audit=post_model_audit,
        fold_isolation=fold_isolation,
    )


def _pre_model_audit_payload(
    prepared: PreparedArtifacts, source_meta: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "source": prepared.pre_model_report.get("source", source_meta.get("source")),
        "entity_id": prepared.pre_model_report.get("entity_id"),
        "panel_config": prepared.pre_model_report.get("panel_config"),
        "config_hash": prepared.pre_model_report.get("config_hash"),
        "bronze_hashes": prepared.pre_model_report.get("bronze_hashes", {}),
        "panel_qa": prepared.panel_qa,
        "quality_reports": prepared.quality_reports,
        "causal_prefix_invariance": prepared.causal_report,
        "coverage": prepared.coverage,
    }


def _split_summary(ev: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n": ev.get("n"),
        "date_min": ev.get("date_min"),
        "date_max": ev.get("date_max"),
        "qlike": ev.get("qlike"),
        "mcs_included": ev.get("mcs", {}).get("included"),
        "checks": ev.get("checks"),
        "conditions": ev.get("conditions"),
    }


def _data_quality_summary(prepared: PreparedArtifacts) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage, raw_rep in prepared.quality_reports.items():
        rep_obj = cast("object", raw_rep)
        if not isinstance(rep_obj, Mapping):
            continue
        rep = cast("Mapping[str, Any]", rep_obj)
        if "issues" not in rep:
            continue
        raw_issues = cast("object", rep.get("issues", []))
        issue_items = (
            list(cast("list[object] | tuple[object, ...]", raw_issues))
            if isinstance(raw_issues, (list, tuple))
            else []
        )
        issues = [
            cast("Mapping[str, Any]", item) for item in issue_items if isinstance(item, Mapping)
        ]
        out[stage] = {
            "passed": bool(
                rep.get("passed", not any(i.get("severity") == "error" for i in issues))
            ),
            "n_errors": sum(1 for i in issues if i.get("severity") == "error"),
            "n_warnings": sum(1 for i in issues if i.get("severity") == "warning"),
            "codes": [str(i.get("code")) for i in issues],
        }
    return out


def _evaluation_summary(
    *,
    manifest: Mapping[str, Any],
    out_dir: Path,
    verdict: Mapping[str, Any],
    dev_eval: Mapping[str, Any],
    lockbox_eval: Mapping[str, Any],
    prepared: PreparedArtifacts,
    training_audit: Mapping[str, Any],
    post_model_audit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "run_id": manifest["run_id"],
        "artifact_dir": str(out_dir),
        "manifest_sha256": manifest["manifest_sha256"],
        "verdict": verdict["verdict"],
        "verdict_reasons": verdict["reasons"],
        "dev": _split_summary(dev_eval),
        "lockbox": _split_summary(lockbox_eval),
        "pre_model_panel_issues": len(prepared.panel_qa.get("issues", [])),
        "pre_model_panel_errors": [
            i for i in prepared.panel_qa.get("issues", []) if i.get("severity") == "error"
        ],
        "pre_model_panel_warnings": [
            i for i in prepared.panel_qa.get("issues", []) if i.get("severity") == "warning"
        ],
        "pre_model_data_quality": _data_quality_summary(prepared),
        "coverage": prepared.coverage,
        "causal_pivots_checked": len(prepared.causal_report.get("pivots", [])),
        "causal_prefix_invariance_passed": bool(prepared.causal_report.get("passed", False)),
        "post_model_issues": post_model_audit.get("n_issues"),
        "post_model_errors": post_model_audit.get("n_errors"),
        "post_model_warnings": post_model_audit.get("n_warnings"),
        "post_model_issues_detail": post_model_audit.get("issues", []),
        "training_audit": training_audit,
    }


def evaluate_and_write(
    *,
    root: Path,
    cfg: RunConfig,
    accel: AcceleratorContext,
    source_meta: Mapping[str, Any],
    prepared: PreparedArtifacts,
    walk: WalkForwardResult,
) -> tuple[dict[str, Any], Path]:
    bundle = _run_split_evaluations(walk, cfg)
    manifest = build_reforms_manifest(
        root=root,
        cfg=cfg,
        accel=accel,
        source_meta=source_meta,
        prepared=prepared,
        walk=walk,
        dev_eval=bundle.dev_eval,
        lockbox_eval=bundle.lockbox_eval,
        verdict=bundle.verdict,
        training_audit=bundle.training_audit,
        post_model_audit=bundle.post_model_audit,
        fold_isolation=bundle.fold_isolation,
    )
    out_dir = write_artifacts(
        root=root,
        manifest=manifest,
        oof=walk.oof,
        fold_records=walk.fold_records,
        seed_diagnostics=walk.seed_diagnostics,
        training_audit=bundle.training_audit,
        post_model_audit=bundle.post_model_audit,
        fold_isolation=bundle.fold_isolation,
        dev_eval=bundle.dev_eval,
        lockbox_eval=bundle.lockbox_eval,
        verdict=bundle.verdict,
        cfg=cfg,
        pre_model_audit=_pre_model_audit_payload(prepared, source_meta),
    )
    summary = _evaluation_summary(
        manifest=manifest,
        out_dir=out_dir,
        verdict=bundle.verdict,
        dev_eval=bundle.dev_eval,
        lockbox_eval=bundle.lockbox_eval,
        prepared=prepared,
        training_audit=bundle.training_audit,
        post_model_audit=bundle.post_model_audit,
    )
    return (summary, out_dir)
