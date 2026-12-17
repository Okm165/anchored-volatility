"""Post-training audit for cross-attention net diagnostics and seed variance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from vol_core.audit import emit, issue

from vol_eval.audits.training_checks import (
    audit_gate_and_ensemble_health,
    audit_history_and_epochs,
    audit_numeric_fields,
    audit_seed_grid,
    collect_series,
)

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue

    from vol_eval.audits.common import SeedVarianceResult, TrainingAuditResult


_REQUIRED_DIAG_FIELDS: tuple[str, ...] = (
    "fold_id",
    "seed",
    "step0_anchor_max_rel_diff",
    "step1_gate",
    "final_gate",
    "member_log_eta_std",
    "best_epoch",
    "epochs_run",
    "initial_val_qlike",
    "best_val_qlike",
    "step0_gate_grad",
    "nan_detected",
)


def _nanmedian(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64))) if values else float("nan")


def audit_training_diagnostics(
    seed_diags: Sequence[object],
    *,
    expected_seeds_per_fold: int | None = None,
    expected_seeds: Sequence[int] | None = None,
    expected_fold_ids: Sequence[object] | None = None,
) -> TrainingAuditResult:
    """Audit per-seed AnchoredNewsVolatilityNet diagnostics and fold/seed coverage."""
    if not seed_diags:
        if expected_seeds_per_fold is not None:
            return {
                "passed": False,
                "n_seed_runs": 0,
                "issues": [
                    issue(
                        "missing_training_diagnostics",
                        "error",
                        1,
                        "net seed diagnostics are required but the diagnostics list is empty",
                    ).to_dict()
                ],
                "summary": {},
            }
        return {"passed": True, "n_seed_runs": 0, "issues": [], "summary": {}}
    issues: list[AuditIssue] = []
    valid_diags: list[dict[str, Any]] = []
    malformed_rows = 0
    for item in seed_diags:
        if isinstance(item, Mapping):
            valid_diags.append(dict(cast("Mapping[str, Any]", item)))
        else:
            malformed_rows += 1
    emit(
        issues,
        "invalid_training_diagnostics_rows",
        malformed_rows,
        "per-seed training diagnostics contain non-object entries",
    )
    for idx, diag in enumerate(valid_diags):
        missing = [key for key in _REQUIRED_DIAG_FIELDS if key not in diag]
        if missing:
            emit(
                issues,
                "training_diagnostics_missing_fields",
                len(missing),
                f"row {idx} is missing required training diagnostic fields: {missing}",
                examples=missing,
            )
    grid_issues, fold_seed_counts = audit_seed_grid(
        valid_diags,
        expected_seeds_per_fold,
        expected_seeds=expected_seeds,
        expected_fold_ids=expected_fold_ids,
    )
    issues.extend(grid_issues)
    series = collect_series(valid_diags)
    issues.extend(audit_history_and_epochs(valid_diags))
    issues.extend(audit_numeric_fields(valid_diags, series))
    gate_issues, frac_zero_final, frac_effective_closed = audit_gate_and_ensemble_health(
        series, len(valid_diags), 0.0001
    )
    issues.extend(gate_issues)
    fold_ids = [d.get("fold_id") for d in valid_diags if "fold_id" in d]
    n_folds = len({str(x) for x in fold_ids}) if fold_ids else None
    summary: dict[str, Any] = {
        "n_seed_runs": len(valid_diags),
        "n_folds": n_folds,
        "fold_seed_counts": fold_seed_counts,
        "max_step0_anchor_rel_diff": max(series.anchor_rel) if series.anchor_rel else float("nan"),
        "median_step1_gate": _nanmedian(series.gate_step1),
        "median_final_gate": _nanmedian(series.gate_final),
        "median_abs_final_gate_tanh": float(np.median(np.abs(series.gate_tanh)))
        if series.gate_tanh
        else float("nan"),
        "fraction_final_gate_near_zero": frac_zero_final,
        "fraction_final_gate_effectively_closed": frac_effective_closed,
        "min_member_log_eta_std": min(series.member_std) if series.member_std else float("nan"),
        "median_member_log_eta_std": _nanmedian(series.member_std),
        "min_member_delta_eta_std": min(series.member_delta_std)
        if series.member_delta_std
        else float("nan"),
        "median_member_delta_eta_std": _nanmedian(series.member_delta_std),
        "fraction_best_epoch_zero": float(
            cast("float", np.mean(np.asarray(series.best_epochs, dtype=np.int64) == 0))
        )
        if series.best_epochs
        else float("nan"),
        "median_best_epoch": _nanmedian([float(x) for x in series.best_epochs]),
        "median_epochs_run": _nanmedian([float(x) for x in series.epochs_run]),
        "mean_val_qlike_improvement": float(np.mean(series.val_impr))
        if series.val_impr
        else float("nan"),
        "max_abs_step0_gate_grad": float(np.max(np.abs(series.step0_gate_grads)))
        if series.step0_gate_grads
        else float("nan"),
    }
    return {
        "passed": not any(i.severity == "error" for i in issues),
        "n_seed_runs": len(valid_diags),
        "issues": [i.to_dict() for i in issues],
        "summary": summary,
    }


def seed_variance_diagnostics(seed_predictions: np.ndarray) -> SeedVarianceResult:
    """Quantify seed underspecification from shape (S, N) predictions in variance space."""
    arr = np.asarray(seed_predictions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return _empty_seed_variance(0, 0, [])
    anomalies: list[str] = []
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        anomalies.append("non-finite or non-positive seed predictions in variance-space ensemble")
        valid_cols = np.all(np.isfinite(arr) & (arr > 0.0), axis=0)
        arr_valid = arr[:, valid_cols] if np.any(valid_cols) else None
    else:
        arr_valid = arr
    if arr_valid is None or arr_valid.shape[1] == 0:
        return _empty_seed_variance(int(arr.shape[0]), int(arr.shape[1]), anomalies)
    mean = np.mean(arr_valid, axis=0)
    std = np.std(arr_valid, axis=0, ddof=0)
    cv = std / np.maximum(mean, 1e-300)
    if arr_valid.shape[0] > 1:
        if float(np.max(cv)) < 1e-12:
            anomalies.append(
                "identical predictions across seeds (ensemble has zero seed diversity)"
            )
        if float(np.quantile(cv, 0.99)) > 0.5:
            anomalies.append("seed instability: p99 coefficient of variation across seeds > 50%")
    return {
        "n_seeds": int(arr.shape[0]),
        "n_obs": int(arr.shape[1]),
        "mean_seed_cv": float(np.mean(cv)),
        "median_seed_cv": float(np.median(cv)),
        "p99_seed_cv": float(np.quantile(cv, 0.99)),
        "max_seed_cv": float(np.max(cv)),
        "anomalies": anomalies,
    }


def _empty_seed_variance(n_seeds: int, n_obs: int, anomalies: list[str]) -> SeedVarianceResult:
    return {
        "n_seeds": n_seeds,
        "n_obs": n_obs,
        "mean_seed_cv": float("nan"),
        "median_seed_cv": float("nan"),
        "p99_seed_cv": float("nan"),
        "max_seed_cv": float("nan"),
        "anomalies": anomalies,
    }
