"""REFORMS manifest assembly and code/environment provenance."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from vol_core.hashing import sha256_file
from vol_core.validation import is_strict_int
from vol_core.values import canonical_json, json_safe
from vol_data.io import dataframe_content_sha256
from vol_features.panel_schema import MARKET_FEATURES
from vol_models.neural.text_config import MAX_CHRONO_CHECKPOINT_YEAR

from vol_eval.config import MODEL_NAMES
from vol_eval.evaluation import strip_split_eval_for_json
from vol_eval.provenance import environment_info, source_tree_hash

if TYPE_CHECKING:
    from pathlib import Path

    from vol_models.neural.rocm_runtime import AcceleratorContext

    from vol_eval.config import RunConfig
    from vol_eval.preparation import PreparedArtifacts
    from vol_eval.walk_forward import WalkForwardResult


def _study_goals_section(cfg: RunConfig) -> dict[str, Any]:
    return {
        "hypothesis": (
            f"Point-in-time pre-open caused text features reduce "
            f"1-day regular-session {cfg.entity_id} 5m "
            f"RV QLIKE over the internal convex QLIKE-PDV-CJ-VIX anchor using past "
            f"realized-vol memory, lagged implied-vol surface and causal text."
        ),
        "decision_clock": "09:25:00 America/New_York converted to UTC per XNYS session (DST-safe)",
        "final_model": "AnchoredNewsVolatilityNet",
        "models_evaluated": list(MODEL_NAMES),
        "verdict_rule": (
            f"Promotion requires MCS exclusion of the anchor, net beating anchor in DM-HLN "
            f"p<{cfg.dm_alpha:g}, and calm-regime guardrail on BOTH "
            f"{cfg.dev_start}..{cfg.dev_end} OOF and {cfg.lockbox_start}..{cfg.lockbox_end} "
            f"post-cutoff lockbox."
        ),
    }


def _issue_counts_by_code(report: Mapping[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    raw_issues = cast("object", report.get("issues", []))
    if not isinstance(raw_issues, (list, tuple)):
        return out
    for raw_item in cast("list[object] | tuple[object, ...]", raw_issues):
        if isinstance(raw_item, Mapping):
            item = cast("Mapping[str, Any]", raw_item)
            code = str(item.get("code", ""))
            out[code] = out.get(code, 0) + int(item.get("count", 0) or 0)
    return out


def _data_section(
    cfg: RunConfig, source_meta: Mapping[str, Any], prepared: PreparedArtifacts
) -> dict[str, Any]:
    qr = prepared.quality_reports
    raw_news_q = cast("object", qr.get("news"))
    raw_bars_q = cast("object", qr.get("bars"))
    news_q: Mapping[str, Any] = (
        cast("Mapping[str, Any]", raw_news_q)
        if isinstance(raw_news_q, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    bars_q: Mapping[str, Any] = (
        cast("Mapping[str, Any]", raw_bars_q)
        if isinstance(raw_bars_q, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    news_counts = _issue_counts_by_code(news_q)
    bars_counts = _issue_counts_by_code(bars_q)
    quality_summary: dict[str, Any] = {}
    for stage in ("bars", "news", "cboe"):
        raw_rep = cast("object", qr.get(stage))
        rep: Mapping[str, Any] = (
            cast("Mapping[str, Any]", raw_rep)
            if isinstance(raw_rep, Mapping)
            else cast("Mapping[str, Any]", {})
        )
        quality_summary[stage] = {
            "passed": rep.get("passed"),
            "issues": rep.get("issues", []),
        }
    return {
        "source": source_meta,
        "entity_id": cfg.entity_id,
        "bronze_hashes": prepared.pre_model_report.get("bronze_hashes", {}),
        "quality_reports": prepared.quality_reports,
        "data_quality_summary": quality_summary,
        "coverage": prepared.coverage,
        "excluded_half_days": int(
            (
                ~prepared.panel.get_column("target_valid")
                & prepared.panel.get_column("is_half_day")
            ).sum()
        ),
        "excluded_corrupted_news_timestamps": news_counts.get(
            "midnight_truncated_timestamps_dropped", 0
        )
        + news_counts.get("future_news_timestamps", 0)
        + news_counts.get("null_news_timestamps", 0),
        "duplicate_news_dropped": news_counts.get("duplicate_article_ids_dropped", 0),
        "excluded_bar_anomalies": {
            "quarantined_rows": int(qr.get("rows_quarantined_bars", 0) or 0),
            "extended_hours_dropped": bars_counts.get("extended_hours_bars_dropped", 0),
            "non_session_dropped": bars_counts.get("non_session_bars_dropped", 0),
            "misaligned_dropped": bars_counts.get("misaligned_bar_timestamps", 0),
            "duplicates_dropped": bars_counts.get("duplicate_bars_dropped", 0),
        },
        "pre_model_panel_audit": prepared.panel_qa,
        "raw_cross_checks": {
            "bars": bool(prepared.panel_qa.get("stats", {}).get("raw_bars_cross_checked")),
            "news": bool(prepared.panel_qa.get("stats", {}).get("raw_news_cross_checked")),
            "cboe": bool(prepared.panel_qa.get("stats", {}).get("raw_cboe_cross_checked")),
        },
    }


def _code_section(cfg: RunConfig, env: dict[str, Any], tree: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": tree,
        "config": cfg.to_dict(),
        "config_sha256": cfg.config_hash,
        "environment": env,
        "seeds": list(cfg.seeds),
    }


def _preprocessing_section(cfg: RunConfig) -> dict[str, Any]:
    return {
        "fold_isolated_standardizer": {
            "winsor_q": list(cfg.winsor_q),
            "zscore": True,
            "fitted_on": "inner train [0:cut) only",
        },
        "relative_eta_clip": {
            "half_width": cfg.eta_half_width,
            "reference": "fold log-mean of training y_rv",
        },
        "text_encoder": cfg.text_encoder,
        "chrono_bert_single_checkpoint_per_fold": cfg.text_encoder == "chrono",
        "embedding_cache_by_model_id": True,
        "glm_l2_penalty": cfg.glm_l2,
        "max_headlines": cfg.max_headlines,
        "text_window": "up-to-64-most-recent-strictly-pre-cutoff-24h",
        "net_ensemble": "5-random-seeds-variance-space-mean",
    }


def _embedding_cache_provenance(root: Path, walk: WalkForwardResult) -> dict[str, Any]:
    raw_loaded = cast("object", walk.encoder_info.get("loaded", {}))
    if not isinstance(raw_loaded, Mapping):
        return {}
    loaded = cast("Mapping[str, Any]", raw_loaded)
    out: dict[str, Any] = {}
    for model_id, raw_entry in sorted(loaded.items()):
        entry_obj = cast("object", raw_entry)
        if not isinstance(entry_obj, Mapping):
            continue
        entry = cast("Mapping[str, Any]", entry_obj)
        rel_dir = entry.get("cache_relative_dir")
        if not isinstance(rel_dir, str) or not rel_dir:
            continue
        cache_dir = root / rel_dir
        files: dict[str, str] = {}
        for name in ("meta.json", "embeddings.parquet"):
            path = cache_dir / name
            if path.is_file():
                files[name] = sha256_file(path)
        count: int | None = None
        meta_path = cache_dir / "meta.json"
        if meta_path.is_file():
            try:
                meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta_obj, dict):
                    meta_map = cast("dict[str, Any]", meta_obj)
                    raw_count: object = meta_map.get("count")
                    if is_strict_int(raw_count):
                        count = raw_count
            except Exception:
                count = None
        out[model_id] = {
            "cache_relative_dir": rel_dir,
            "n_embeddings": count,
            "files": files,
        }
    return out


def _models_section(root: Path, cfg: RunConfig, walk: WalkForwardResult) -> dict[str, Any]:
    return {
        "anchor": {
            "role": "fold-local convex QLIKE Gamma-GLM skip anchor inside the final model",
            "features": list(MARKET_FEATURES),
            "n_features": len(MARKET_FEATURES),
            "l2_penalty": cfg.glm_l2,
        },
        "net": {
            "type": (
                "AnchoredNewsVolatilityNet (PLR + continuous-time text cross-attention "
                "+ SwiGLU + TabM-mini K=16 + zero-init tanh gate over convex GLM anchor)"
            ),
            "anchor_features": list(MARKET_FEATURES),
            "market_features": list(MARKET_FEATURES),
            "max_headlines": cfg.max_headlines,
            "text_encoder": cfg.text_encoder,
            "text_window": "up-to-64-most-recent-strictly-pre-cutoff-24h",
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_plr_freqs": cfg.n_plr_freqs,
            "d_plr_embed": cfg.d_plr_embed,
            "k_ensemble": cfg.k_ensemble,
            "dropout": cfg.dropout,
            "attn_half_lives_hours": [1.0, 48.0],
            "optimizer": {
                "name": "AdamW",
                "lr_neural": cfg.lr_neural,
                "lr_anchor": cfg.lr_anchor,
                "weight_decay": cfg.weight_decay,
                "anchor_weight_decay": cfg.anchor_weight_decay,
                "grad_clip": cfg.grad_clip,
                "max_epochs": cfg.max_epochs,
                "patience": cfg.patience,
            },
            "ensemble": "5-random-seeds-variance-space-mean",
            "encoders_loaded": walk.encoder_info,
            "embedding_cache_provenance": _embedding_cache_provenance(root, walk),
            "seeds": list(cfg.seeds),
        },
    }


# Explicit 8-module x 4-item = 32-item consensus checklist.
_CHECKLIST_SPEC: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "01_study_goals",
        (
            "Point-in-time hypothesis and decision clock stated",
            "Broad-market VTI next-session 5m RV target and decision clock fixed",
            "Final-model promotion gate and verdict table documented",
            "Synthetic runs separated from scientific market evidence",
        ),
    ),
    (
        "02_data",
        (
            "Bronze/silver/gold SHA-256 lineage and bronze manifest verification",
            "Banned data sources excluded and provider constraints enforced",
            "Excluded half-days, corrupted timestamps and bar/news anomalies counted",
            "Pre-model panel audit and raw-frame cross-checks passed",
        ),
    ),
    (
        "03_code_computation",
        (
            "Source-tree, lockfile, package configs and config SHA-256 recorded",
            "Python/package/torch/HIP environment provenance recorded",
            "No hand-written keyword lexicon or ad-hoc heuristic in the final model path",
            "Artifact SHA-256 manifest and deterministic run hashing",
        ),
    ),
    (
        "04_preprocessing",
        (
            "Fold-isolated Winsor/Z-score preprocessing fitted on inner train only",
            "Relative log-variance clipping centred on fold log-mean",
            "Exact normalized exponential-decay monoid primitives",
            "BNS C+J identity, strict pre-cutoff buckets and most-recent-64 causal text windows",
        ),
    ),
    (
        "05_models",
        (
            "Fold-local convex QLIKE Gamma-GLM skip anchor with scale equivariance",
            "AnchoredNewsVolatilityNet final model with PLR, cross-attention and SwiGLU",
            "Zero-value sink, continuous-time decay bias and TabM-mini K=16 ensemble",
            "Zero-initialized tanh gate and variance-space ensemble aggregation",
        ),
    ),
    (
        "06_evaluation",
        (
            "Fixed rolling walk-forward on full-coverage news era with 22-day embargo",
            "DM-HLN with HLN finite-sample correction and Bartlett HAC",
            "arch.bootstrap MCS size=0.10 reps=5000 CBB method=max seed=42",
            "Calm bottom-quartile vs top-quartile high-VIX slice audit",
        ),
    ),
    (
        "07_leakage_validity",
        (
            "0-bit causal prefix invariance proof across random pivots",
            "Rolling fold ordering, geometry and single-checkpoint audit",
            "ChronoBERT checkpoint min(Y-1,2024) with cache isolation",
            "Zero future label/feature leakage in inner train/embargo/val split",
        ),
    ),
    (
        "08_results_verdict",
        (
            "QLIKE, DM-HLN, MCS p-values and verdict on dev and lockbox",
            "Training diagnostics and post-model anomaly audit recorded",
            "REFORMS manifest self-hash and deterministic manifest payload",
            "Final verdict, reasons and both-split requirement emitted",
        ),
    ),
)


def _checklist_section() -> dict[str, Any]:
    items = [
        {
            "id": f"{module[:2]}.{idx}",
            "module": module,
            "requirement": requirement,
            "evidence_path": f"modules.{module}",
        }
        for module, requirements in _CHECKLIST_SPEC
        for idx, requirement in enumerate(requirements, start=1)
    ]
    return {"n_modules": len(_CHECKLIST_SPEC), "n_items": len(items), "items": items}


def _evaluation_section(cfg: RunConfig, walk: WalkForwardResult) -> dict[str, Any]:
    return {
        "data_start": cfg.data_start,
        "rolling_window_days": cfg.window_days,
        "refit_step_days": cfg.refit_step,
        "inner_embargo_days": cfg.embargo_days,
        "inner_validation_days": cfg.val_days,
        "loss": "Patton (2011) QLIKE",
        "dm": {
            "hln_correction": True,
            "bartlett_hac_lags": cfg.dm_horizon - 1,
            "alpha": cfg.dm_alpha,
        },
        "mcs": cfg.mcs_config,
        "dev_period": [cfg.dev_start, cfg.dev_end],
        "lockbox_period": [cfg.lockbox_start, cfg.lockbox_end],
        "fold_reports": walk.fold_reports,
    }


def _leakage_section(
    prepared: PreparedArtifacts, fold_isolation: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "causal_prefix_invariance": prepared.causal_report,
        "fold_isolation": fold_isolation,
        "single_checkpoint_rule": (
            f"test block split at calendar-year boundaries; "
            f"Y uses min(Y-1,{MAX_CHRONO_CHECKPOINT_YEAR})"
        ),
        "no_shuffle_no_random_kfold": True,
    }


def _results_section(
    walk: WalkForwardResult,
    dev_eval: Mapping[str, Any],
    lockbox_eval: Mapping[str, Any],
    verdict: Mapping[str, Any],
    training_audit: Mapping[str, Any],
    post_model_audit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "dev": strip_split_eval_for_json(dev_eval),
        "lockbox": strip_split_eval_for_json(lockbox_eval),
        "training_diagnostics_audit": training_audit,
        "post_model_anomaly_audit": post_model_audit,
        "verdict": verdict,
        "oof_rows": walk.oof.height,
        "oof_content_sha256": dataframe_content_sha256(walk.oof),
    }


def build_reforms_manifest(
    *,
    root: Path,
    cfg: RunConfig,
    accel: AcceleratorContext,
    source_meta: Mapping[str, Any],
    prepared: PreparedArtifacts,
    walk: WalkForwardResult,
    dev_eval: Mapping[str, Any],
    lockbox_eval: Mapping[str, Any],
    verdict: Mapping[str, Any],
    training_audit: Mapping[str, Any],
    post_model_audit: Mapping[str, Any],
    fold_isolation: Mapping[str, Any],
) -> dict[str, Any]:
    env = environment_info(accel)
    tree = source_tree_hash(root)
    modules = {
        "01_study_goals": _study_goals_section(cfg),
        "02_data": _data_section(cfg, source_meta, prepared),
        "03_code_computation": _code_section(cfg, env, tree),
        "04_preprocessing": _preprocessing_section(cfg),
        "05_models": _models_section(root, cfg, walk),
        "06_evaluation": _evaluation_section(cfg, walk),
        "07_leakage_validity": _leakage_section(prepared, fold_isolation),
        "08_results_verdict": _results_section(
            walk, dev_eval, lockbox_eval, verdict, training_audit, post_model_audit
        ),
    }
    manifest_payload = json_safe(
        {
            "schema": "REFORMS-anchored-volatility-v1",
            "modules": modules,
            "consensus_checklist": _checklist_section(),
            "config_sha256": cfg.config_hash,
            "source": source_meta.get("source"),
        }
    )
    canonical = canonical_json(manifest_payload)
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest = dict(manifest_payload)
    manifest["run_id"] = sha[:12]
    manifest["manifest_sha256"] = sha
    manifest["note"] = "Deterministic REFORMS manifest (no wall-clock timestamp in hashed payload)."
    return manifest
