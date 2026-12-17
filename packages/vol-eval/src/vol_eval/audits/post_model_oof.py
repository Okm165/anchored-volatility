"""Post-model OOF audits: predictions, seed ensembles, features, fold/date reconciliation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from vol_core.audit import add_issue, emit, issue
from vol_core.values import coerce_finite_float

from vol_eval.audits.common import (
    SPLIT_NAMES,
    fold_record_split,
    numeric_float_array,
    split_frames,
)
from vol_eval.config import MODEL_NAMES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import polars as pl
    from vol_core.audit import AuditIssue


def _numeric_array(frame: pl.DataFrame, col: str) -> np.ndarray | None:
    """Numeric column values with Null dtype treated as all-NaN (never silently valid)."""
    return numeric_float_array(frame, col, null_as_nan=True)


def audit_y_targets(oof: pl.DataFrame) -> list[AuditIssue]:
    if oof.height == 0:
        return []
    if "y_rv" not in oof.columns:
        return [
            issue(
                "oof_missing_y_targets",
                "error",
                1,
                "OOF frame is missing required y_rv target column",
            )
        ]
    arr = _numeric_array(oof, "y_rv")
    if arr is None:
        return [
            issue("oof_non_numeric_targets", "error", oof.height, "OOF y_rv column is not numeric")
        ]
    bad = int(np.sum(~np.isfinite(arr) | (arr <= 0.0)))
    if bad:
        return [
            issue(
                "oof_invalid_targets",
                "error",
                bad,
                "OOF y_rv contains null, non-finite or non-positive values",
            )
        ]
    return []


def _audit_model_predictions(
    sub: pl.DataFrame, split_name: str, *, max_ratio: float | None
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if sub.height == 0:
        return issues
    for model_name in MODEL_NAMES:
        col = f"pred_{model_name}"
        if col not in sub.columns:
            continue
        vals = _numeric_array(sub, col)
        if vals is None:
            emit(
                issues,
                f"{split_name}_{model_name}_non_numeric_predictions",
                sub.height,
                f"{split_name} {model_name} prediction column is not numeric",
            )
            continue
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            emit(
                issues,
                f"{split_name}_{model_name}_nonfinite_predictions",
                vals.size,
                f"{split_name} {model_name} predictions are all non-finite",
            )
            continue
        emit(
            issues,
            f"{split_name}_{model_name}_nonfinite_predictions",
            vals.size - finite.size,
            f"{split_name} {model_name} has non-finite predictions",
        )
        emit(
            issues,
            f"{split_name}_{model_name}_nonpositive_predictions",
            int(np.sum(finite <= 0.0)),
            f"{split_name} {model_name} has non-positive variance-space predictions",
        )
        if finite.size >= 2 and np.all(finite > 0.0):
            cv = float(np.std(finite) / np.mean(finite))
            emit(
                issues,
                f"{split_name}_{model_name}_degenerate_forecast",
                1 if cv < 1e-12 else 0,
                f"{split_name} {model_name} predictions are constant (CV={cv:.2e})",
                severity="warning",
            )
            if max_ratio is not None:
                ratio = float(np.max(finite) / np.min(finite))
                if ratio > max_ratio:
                    add_issue(
                        issues,
                        f"{split_name}_{model_name}_range_exceeds_eta_clip",
                        f"{split_name} {model_name} max/min prediction ratio "
                        f"{ratio:.3e} exceeds exp(2*eta_half_width)={max_ratio:.3e}",
                        severity="warning",
                    )
    return issues


def audit_prediction_columns(oof: pl.DataFrame, eta_half_width: float) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if "split" not in oof.columns or oof.height == 0:
        return issues
    required = list(MODEL_NAMES)
    missing = [f"pred_{m}" for m in required if f"pred_{m}" not in oof.columns]
    emit(
        issues,
        "missing_prediction_columns",
        len(missing),
        f"OOF is missing required prediction columns: {missing}",
    )
    max_ratio = math.exp(2.0 * eta_half_width) * (1.0 + 1e-06) if eta_half_width > 0 else None
    for split_name, sub in split_frames(oof).items():
        issues.extend(_audit_model_predictions(sub, split_name, max_ratio=max_ratio))
    return issues


def _audit_split_seed_ensemble(
    sub: pl.DataFrame, seed_cols: list[str], split_name: str
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    seed_matrix: list[np.ndarray] = []
    for col in seed_cols:
        arr = _numeric_array(sub, col)
        if arr is None:
            emit(
                issues,
                f"{split_name}_net_seed_non_numeric",
                sub.height,
                f"{split_name} per-seed net column {col!r} is not numeric",
            )
            return issues
        seed_matrix.append(arr)
    all_seeds = np.stack(seed_matrix, axis=0)
    bad = int(np.sum(~np.isfinite(all_seeds) | ~(all_seeds > 0.0)))
    if bad:
        emit(
            issues,
            f"{split_name}_net_seed_nonfinite",
            bad,
            f"{split_name} per-seed net predictions contain non-finite/non-positive values",
        )
        return issues
    mean_seeds = np.mean(all_seeds, axis=0)
    pred_net = _numeric_array(sub, "pred_net") if "pred_net" in sub.columns else None
    if (
        pred_net is not None
        and np.all(np.isfinite(pred_net))
        and not np.allclose(mean_seeds, pred_net, rtol=1e-09, atol=1e-12)
    ):
        rel_diff = np.abs(mean_seeds - pred_net) / np.maximum(np.abs(pred_net), 1e-300)
        max_rel = float(np.max(rel_diff))
        add_issue(
            issues,
            f"{split_name}_net_seed_ensemble_mismatch",
            f"{split_name} pred_net does not equal variance-space mean of "
            f"net_seed_* columns (max rel diff {max_rel:.3e})",
        )
    return issues


def audit_net_seed_columns(
    oof: pl.DataFrame, expected_seeds: Sequence[int] | None = None
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if not (oof.height > 0 and "pred_net" in oof.columns):
        return issues
    seed_cols = sorted(c for c in oof.columns if c.startswith("net_seed_"))
    if not seed_cols:
        return [
            issue(
                "net_seed_columns_missing",
                "error",
                1,
                "final cross-attention model OOF contains no per-seed net_seed_* columns",
            )
        ]
    if expected_seeds is not None:
        expected_cols = {f"net_seed_{s}" for s in expected_seeds}
        missing = sorted(expected_cols - set(seed_cols))
        extra = sorted(set(seed_cols) - expected_cols)
        emit(
            issues,
            "net_seed_columns_mismatch",
            len(missing) + len(extra),
            f"net per-seed columns do not match configured seeds: missing={missing}, extra={extra}",
        )
    for split_name, sub in split_frames(oof).items():
        if sub.height > 0:
            issues.extend(_audit_split_seed_ensemble(sub, seed_cols, split_name))
    return issues


_OOF_FEATURE_CHECKS: tuple[tuple[str, Callable[[np.ndarray], np.ndarray], str], ...] = (
    (
        "has_news",
        lambda a: ~np.isfinite(a) | ~((a == 0.0) | (a == 1.0)),
        "has_news must be finite and binary in {0,1}",
    ),
    (
        "vix_lag1",
        lambda a: ~np.isfinite(a) | (a <= 0.0),
        "vix_lag1 must be finite and strictly positive",
    ),
    (
        "n_news_bucket",
        lambda a: ~np.isfinite(a) | (a < 0.0) | (a != np.floor(a)),
        "n_news_bucket must be finite non-negative integers",
    ),
    ("z_f", lambda a: ~np.isfinite(a), "z_f must be finite"),
)


def audit_oof_input_features(oof: pl.DataFrame) -> list[AuditIssue]:
    """Validate required OOF input columns used by evaluation and guardrails."""
    issues: list[AuditIssue] = []
    if "split" not in oof.columns or oof.height == 0:
        return issues
    for split_name, sub in split_frames(oof).items():
        if sub.height == 0:
            continue
        for col, invalid_mask, detail in _OOF_FEATURE_CHECKS:
            if col not in sub.columns:
                emit(
                    issues,
                    f"{split_name}_oof_{col}_missing",
                    1,
                    f"{split_name} OOF is missing required input column {col}",
                )
                continue
            arr = _numeric_array(sub, col)
            if arr is None:
                emit(
                    issues,
                    f"{split_name}_oof_{col}_non_numeric",
                    sub.height,
                    f"{split_name} OOF {col} is not numeric",
                )
                continue
            emit(
                issues,
                f"{split_name}_oof_{col}_invalid",
                int(np.sum(invalid_mask(arr))),
                f"{split_name} OOF {detail}",
            )
    return issues


def audit_net_collapse(oof: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    for split_name, sub in split_frames(oof).items():
        if sub.height == 0 or "pred_net" not in sub.columns:
            continue
        net = _numeric_array(sub, "pred_net")
        if net is None or not np.all(np.isfinite(net)):
            continue
        anchor_col = "pred_anchor"
        if anchor_col not in sub.columns:
            continue
        anchor = _numeric_array(sub, anchor_col)
        if anchor is None or not np.all(np.isfinite(anchor)):
            continue
        rel = _max_rel_diff(net, anchor)
        if rel >= 1e-06:
            continue
        code = (
            "net_collapsed_to_anchor" if split_name == "dev" else "lockbox_net_collapsed_to_anchor"
        )
        add_issue(
            issues,
            code,
            f"{split_name} net OOF predictions are identical to the anchor "
            f"(max rel diff {rel:.2e}); cross-attention branch contributed zero.",
            severity="info",
        )
    return issues


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def audit_fold_news_support(fold_records: Sequence[object]) -> list[AuditIssue]:
    """Flag splits whose inner training windows contain no news observations."""
    issues: list[AuditIssue] = []
    for split_name in SPLIT_NAMES:
        records: list[object] = []
        for raw_r in fold_records:
            split = fold_record_split(raw_r)
            if split is not None and split != split_name:
                continue
            records.append(raw_r)
        fractions: list[float] = []
        malformed = 0
        for record in records:
            if not isinstance(record, Mapping) or "train_news_fraction" not in record:
                continue
            record_map = cast("Mapping[str, Any]", record)
            value = coerce_finite_float(record_map.get("train_news_fraction"))
            if value is None or not 0.0 <= value <= 1.0:
                malformed += 1
            else:
                fractions.append(value)
        emit(
            issues,
            f"{split_name}_invalid_fold_news_fraction",
            malformed,
            f"{split_name} fold_records contain invalid train_news_fraction values",
        )
        if fractions and max(fractions) <= 0.0:
            add_issue(
                issues,
                f"{split_name}_news_absent_in_inner_training",
                f"all {len(fractions)} {split_name} folds have zero news coverage in their "
                "inner training window; the final model sees no news signal during "
                "anchor or cross-attention fitting",
                severity="warning",
                count=len(fractions),
            )
    return issues
