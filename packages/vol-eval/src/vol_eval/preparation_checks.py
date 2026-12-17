"""Prepared-panel provenance and gate checks shared by prepare/train reloads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vol_core.validation import is_sha256_hex, is_strict_int, missing_columns
from vol_data.io import verify_sha256_manifest_exact
from vol_data.lake import bronze_manifest_paths, bronze_paths, default_bronze_layout
from vol_features.panel_schema import PANEL_SCHEMA

from vol_eval.config import PipelineError, RunConfig

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl


def check_panel_config(report: dict[str, Any], cfg: RunConfig) -> None:
    report_entity = report.get("entity_id")
    if report_entity is None or str(report_entity) != cfg.entity_id:
        raise PipelineError(
            f"Prepared gold panel entity_id {report_entity!r} does not match {cfg.entity_id!r}"
        )
    panel_cfg: object = report.get("panel_config")
    if not isinstance(panel_cfg, dict) or "max_headlines" not in panel_cfg:
        raise PipelineError(
            "Pre-model report is missing panel_config.max_headlines; re-run prepare."
        )
    panel_cfg_map = cast("dict[str, Any]", panel_cfg)
    prepared_max_headlines: object = panel_cfg_map["max_headlines"]
    if not is_strict_int(prepared_max_headlines) or prepared_max_headlines < 1:
        raise PipelineError(
            f"Pre-model report panel_config.max_headlines is invalid: {panel_cfg!r}"
        )
    if prepared_max_headlines != cfg.max_headlines:
        raise PipelineError(
            f"Prepared gold panel max_headlines {prepared_max_headlines} "
            f"does not match config {cfg.max_headlines}; "
            f"re-run prepare with the same max_headlines."
        )
    config_hash = report.get("config_hash")
    if config_hash is None:
        if "source" in report or "coverage" in report:
            raise PipelineError(
                "Pre-model report is missing config_hash; re-run prepare to regenerate provenance."
            )
        return
    if not is_sha256_hex(config_hash):
        raise PipelineError(f"Pre-model report config_hash is malformed: {config_hash!r}")
    if config_hash != cfg.config_hash:
        raise PipelineError(
            "Pre-model report config_hash does not match current RunConfig; "
            "re-run prepare with the same configuration before training."
        )


def check_report_gates(report: dict[str, Any], cfg: RunConfig) -> None:
    panel_qa = report.get("panel_qa")
    if not isinstance(panel_qa, dict) or panel_qa.get("passed") is not True:
        raise PipelineError("Pre-model report panel_qa is missing or did not pass; re-run prepare.")
    causal = report.get("causal_prefix_invariance")
    if not isinstance(causal, dict) or causal.get("passed") is not True:
        raise PipelineError(
            "Pre-model report causal_prefix_invariance is missing or did not pass; re-run prepare."
        )
    bronze_hashes: object = report.get("bronze_hashes")
    if not isinstance(bronze_hashes, dict):
        raise PipelineError("Pre-model report is missing bronze_hashes; re-run prepare.")
    bronze_map = cast("dict[str, Any]", bronze_hashes)
    required_bronze = bronze_manifest_paths(default_bronze_layout(cfg.entity_id))
    missing_bronze = [k for k in required_bronze if not isinstance(bronze_map.get(k), str)]
    if missing_bronze:
        raise PipelineError(
            f"Pre-model report bronze_hashes missing "
            f"verified entries {missing_bronze}; re-run "
            f"prepare."
        )
    malformed_bronze = [k for k in required_bronze if not is_sha256_hex(bronze_map.get(k))]
    if malformed_bronze:
        raise PipelineError(
            f"Pre-model report bronze_hashes has malformed "
            f"SHA-256 entries {malformed_bronze}; re-run "
            f"prepare."
        )


def check_panel_schema(panel: pl.DataFrame) -> None:
    missing = missing_columns(panel.columns, PANEL_SCHEMA)
    if missing:
        raise PipelineError(f"Prepared gold panel is missing required columns: {missing}")
    bad_dtypes = [
        f"{col}={panel.schema.get(col)}"
        for col, expected in PANEL_SCHEMA.items()
        if panel.schema.get(col) != expected
    ]
    if bad_dtypes:
        raise PipelineError(
            "Prepared gold panel schema does not match PANEL_SCHEMA: " + ", ".join(bad_dtypes[:5])
        )


def check_bronze_provenance(root: Path, cfg: RunConfig, report: dict[str, Any]) -> None:
    """Reject a prepared panel when current bronze inputs differ from its report."""
    b = bronze_paths(root, cfg.entity_id)
    required = bronze_manifest_paths(default_bronze_layout(cfg.entity_id))
    if not b["sha"].exists() and not any(b[key].exists() for key in ("bars", "news", "volatility")):
        if "source" in report or "coverage" in report:
            raise PipelineError(
                "Prepared gold panel claims bronze provenance but no bronze lake/manifest exists; "
                "re-run prepare with bronze inputs."
            )
        return  # minimal fixture without a bronze lake
    try:
        current = verify_sha256_manifest_exact(root, b["sha"], required)
    except ValueError as exc:
        raise PipelineError(
            f"Prepared gold panel bronze provenance cannot be verified: {exc}"
        ) from exc
    reported: object = report.get("bronze_hashes", {})
    reported_map = cast("dict[str, Any]", reported) if isinstance(reported, dict) else {}
    stale = [key for key in required if reported_map.get(key) != current.get(key)]
    if stale:
        raise PipelineError(
            "Prepared gold panel is stale relative to current bronze inputs "
            f"({stale}); re-run prepare before training."
        )
