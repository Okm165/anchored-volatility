"""Narrow post-training checks: seed grid, histories, numeric bounds and gate/ensemble health."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from vol_core.audit import add_issue, emit
from vol_core.validation import is_strict_int
from vol_core.values import coerce_finite_float, coerce_int, hashable_key

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from vol_core.audit import AuditIssue


_NONFINITE_FIELDS = (
    "step0_anchor_max_rel_diff",
    "initial_val_qlike",
    "best_val_qlike",
    "final_train_qlike",
    "step0_loss",
    "step1_gate",
    "final_gate",
    "final_gate_tanh",
    "step0_gate_grad",
    "member_log_eta_std",
    "member_delta_eta_std",
    "max_grad_norm",
)

_EFFECTIVE_GATE_CLOSED_TANH = 0.01


@dataclass(frozen=True, slots=True)
class TrainingSeries:
    anchor_rel: list[float]
    gate_step1: list[float]
    gate_final: list[float]
    gate_tanh: list[float]
    # Member dispersion is only meaningful when the residual gate is open;
    # closed-gate runs are excluded so collapse diagnostics cannot false-positive.
    member_std: list[float]
    member_delta_std: list[float]
    best_epochs: list[int]
    epochs_run: list[int]
    val_impr: list[float]
    step0_gate_grads: list[float]
    nan_flags: list[bool]


def _gate_tanh(d: Mapping[str, Any]) -> float | None:
    if "final_gate_tanh" in d:
        return coerce_finite_float(d["final_gate_tanh"])
    if "final_gate" in d:
        val = coerce_finite_float(d["final_gate"])
        return math.tanh(val) if val is not None else None
    return None


def collect_series(seed_diags: Sequence[dict[str, Any]]) -> TrainingSeries:
    anchor_rel: list[float] = []
    gate_step1: list[float] = []
    gate_final: list[float] = []
    gate_tanh: list[float] = []
    member_std: list[float] = []
    member_delta_std: list[float] = []
    best_epochs: list[int] = []
    epochs_run: list[int] = []
    val_impr: list[float] = []
    step0_gate_grads: list[float] = []
    nan_flags: list[bool] = []
    for d in seed_diags:
        for key, target in (
            ("step0_anchor_max_rel_diff", anchor_rel),
            ("step1_gate", gate_step1),
            ("final_gate", gate_final),
            ("step0_gate_grad", step0_gate_grads),
        ):
            if key in d and (val := coerce_finite_float(d[key])) is not None:
                target.append(val)
        val = _gate_tanh(d)
        if val is not None:
            gate_tanh.append(val)
        if val is None or abs(val) >= _EFFECTIVE_GATE_CLOSED_TANH:
            member = coerce_finite_float(d.get("member_log_eta_std"))
            if member is not None:
                member_std.append(member)
            delta = coerce_finite_float(d.get("member_delta_eta_std"))
            if delta is not None:
                member_delta_std.append(delta)
        init = coerce_finite_float(d.get("initial_val_qlike")) if "initial_val_qlike" in d else None
        best = coerce_finite_float(d.get("best_val_qlike")) if "best_val_qlike" in d else None
        if init is not None and best is not None:
            val_impr.append(init - best)
        if "best_epoch" in d and (v := coerce_int(d["best_epoch"])) is not None:
            best_epochs.append(v)
        if "epochs_run" in d and (v := coerce_int(d["epochs_run"])) is not None:
            epochs_run.append(v)
        flag = d.get("nan_detected", False)
        nan_flags.append(flag if isinstance(flag, bool) else False)
    return TrainingSeries(
        anchor_rel=anchor_rel,
        gate_step1=gate_step1,
        gate_final=gate_final,
        gate_tanh=gate_tanh,
        member_std=member_std,
        member_delta_std=member_delta_std,
        best_epochs=best_epochs,
        epochs_run=epochs_run,
        val_impr=val_impr,
        step0_gate_grads=step0_gate_grads,
        nan_flags=nan_flags,
    )


def _audit_seed_identities(seed_diags: Sequence[dict[str, Any]]) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    missing_identity: list[str] = []
    for idx, d in enumerate(seed_diags):
        fid_raw, seed_raw = d.get("fold_id"), d.get("seed")
        if fid_raw is None or isinstance(fid_raw, bool) or not is_strict_int(seed_raw):
            missing_identity.append(f"row {idx}: fold_id={fid_raw!r} seed={seed_raw!r}")
    emit(
        issues,
        "training_diagnostics_missing_identity",
        len(missing_identity),
        "per-seed training diagnostics require integer/identifier fold_id and seed",
        examples=missing_identity,
    )
    return issues


def _group_seed_runs_by_fold(
    seed_diags: Sequence[dict[str, Any]],
) -> dict[Any, list[Any]]:
    by_fold: dict[Any, list[Any]] = {}
    for d in seed_diags:
        if "fold_id" in d:
            by_fold.setdefault(hashable_key(d.get("fold_id")), []).append(
                hashable_key(d.get("seed"))
            )
    return by_fold


def _audit_fold_seed_grid(
    by_fold: dict[Any, list[Any]],
    expected_seeds_per_fold: int,
    expected_seeds: Sequence[int] | None,
    expected_fold_ids: Sequence[object] | None,
) -> tuple[list[AuditIssue], dict[str, int]]:
    issues: list[AuditIssue] = []
    if expected_fold_ids is not None:
        expected_keys = {hashable_key(x) for x in expected_fold_ids}
        got_keys = set(by_fold)
        missing = sorted(str(k) for k in expected_keys - got_keys)
        extra = sorted(str(k) for k in got_keys - expected_keys)
        emit(
            issues,
            "seed_grid_fold_set_mismatch",
            len(missing) + len(extra),
            "per-seed training diagnostics do not cover the exact rolling fold set "
            f"(missing={missing[:5]}, extra={extra[:5]})",
        )
    fold_seed_counts: dict[str, int] = {}
    bad_grid: list[str] = []
    dup_runs: list[str] = []
    expected_seed_set = (
        {hashable_key(s) for s in expected_seeds} if expected_seeds is not None else None
    )
    for fid, seeds in sorted(by_fold.items(), key=lambda kv: str(kv[0])):
        fold_seed_counts[str(fid)] = len(seeds)
        if len(seeds) != expected_seeds_per_fold:
            bad_grid.append(f"fold {fid}: {len(seeds)} runs != {expected_seeds_per_fold}")
        if len(set(seeds)) != len(seeds):
            dup_runs.append(f"fold {fid}: duplicate seeds {[str(s) for s in seeds]}")
        if expected_seed_set is not None and set(seeds) != expected_seed_set:
            got_set = set(seeds)
            missing = sorted(str(s) for s in expected_seed_set - got_set)
            extra = sorted(str(s) for s in got_set - expected_seed_set)
            add_issue(
                issues,
                "seed_grid_mismatch",
                f"fold {fid}: seed set mismatch (missing={missing}, extra={extra})",
            )
    emit(
        issues,
        "incomplete_seed_grid",
        len(bad_grid),
        "not every rolling fold has the configured number of seed runs",
        severity="warning",
        examples=bad_grid,
    )
    emit(
        issues,
        "duplicate_seed_runs",
        len(dup_runs),
        "duplicated seed runs within a fold",
        severity="warning",
        examples=dup_runs,
    )
    return issues, fold_seed_counts


def audit_seed_grid(
    seed_diags: Sequence[dict[str, Any]],
    expected_seeds_per_fold: int | None,
    expected_seeds: Sequence[int] | None = None,
    expected_fold_ids: Sequence[object] | None = None,
) -> tuple[list[AuditIssue], dict[str, int]]:
    issues = _audit_seed_identities(seed_diags)
    if not any("fold_id" in d for d in seed_diags) or expected_seeds_per_fold is None:
        return issues, {}
    by_fold = _group_seed_runs_by_fold(seed_diags)
    grid_issues, fold_seed_counts = _audit_fold_seed_grid(
        by_fold, expected_seeds_per_fold, expected_seeds, expected_fold_ids
    )
    issues.extend(grid_issues)
    return issues, fold_seed_counts


def audit_history_and_epochs(seed_diags: Sequence[dict[str, Any]]) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    val_history_nonfinite = malformed_fields = bad_bounds = bad_len = 0
    malformed_examples: list[str] = []
    for idx, d in enumerate(seed_diags):
        hist: object = cast("object", d.get("val_history", []))
        hist_type = type(hist).__name__
        hist_seq: list[object] | tuple[object, ...] | None = None
        if isinstance(hist, (list, tuple)):
            hist_seq = cast("list[object] | tuple[object, ...]", hist)
        if "val_history" in d and hist_seq is None:
            malformed_fields += 1
            if len(malformed_examples) < 5:
                malformed_examples.append(f"row {idx}: val_history is not a list (got {hist_type})")
        elif hist_seq is not None:
            val_history_nonfinite += sum(1 for v in hist_seq if coerce_finite_float(v) is None)
        for key in ("best_epoch", "epochs_run"):
            if key in d and coerce_int(d[key]) is None:
                malformed_fields += 1
                if len(malformed_examples) < 5:
                    malformed_examples.append(f"row {idx}: {key}={d[key]!r} is not an integer")
        if "nan_detected" in d and not isinstance(d["nan_detected"], bool):
            malformed_fields += 1
            if len(malformed_examples) < 5:
                malformed_examples.append(
                    f"row {idx}: nan_detected={d['nan_detected']!r} is not a bool"
                )
        best_i = coerce_int(d.get("best_epoch")) if "best_epoch" in d else None
        epochs_i = coerce_int(d.get("epochs_run")) if "epochs_run" in d else None
        if (
            best_i is not None
            and epochs_i is not None
            and (best_i < 0 or best_i > epochs_i or epochs_i < 1)
        ):
            bad_bounds += 1
        if (
            "val_history" in d
            and hist_seq is not None
            and epochs_i is not None
            and len(hist_seq) != epochs_i + 1
        ):
            bad_len += 1
    emit(
        issues,
        "nonfinite_val_history",
        val_history_nonfinite,
        "validation QLIKE history contains non-finite or non-numeric entries",
    )
    emit(
        issues,
        "invalid_training_diagnostics_types",
        malformed_fields,
        "per-seed training diagnostics contain malformed field types",
        examples=malformed_examples,
    )
    emit(
        issues,
        "invalid_best_epoch_bounds",
        bad_bounds,
        "best_epoch exceeds epochs_run or zero epochs were run",
    )
    emit(
        issues,
        "val_history_length_mismatch",
        bad_len,
        "val_history length != epochs_run + 1",
        severity="warning",
    )
    return issues


def audit_numeric_fields(
    seed_diags: Sequence[dict[str, Any]], series: TrainingSeries
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    emit(
        issues,
        "training_nan",
        sum(series.nan_flags),
        "non-finite loss/gradient detected during training",
    )
    nonfinite_fields: dict[str, int] = {}
    for key in _NONFINITE_FIELDS:
        bad = 0
        for d in seed_diags:
            if key not in d:
                continue
            if coerce_finite_float(d[key]) is None:
                bad += 1
        if bad:
            nonfinite_fields[key] = bad
    if nonfinite_fields:
        add_issue(
            issues,
            "nonfinite_training_diagnostics",
            "per-seed training diagnostics contain non-finite values: "
            + ", ".join((f"{k}={v}" for k, v in sorted(nonfinite_fields.items()))),
            count=sum(nonfinite_fields.values()),
        )
    if series.anchor_rel and max(series.anchor_rel) > 0.0001:
        add_issue(
            issues,
            "step0_anchor_parity_drift",
            f"max step-0 relative anchor parity diff {max(series.anchor_rel):.3e} > 1e-4",
        )
    return issues


def _audit_gate_state(
    series: TrainingSeries, n_runs: int, issues: list[AuditIssue]
) -> tuple[float, float]:
    frac_zero_final = (
        float(np.mean(np.abs(np.array(series.gate_final)) < 1e-08))
        if series.gate_final
        else float("nan")
    )
    emit(
        issues,
        "gate_mostly_closed",
        round(frac_zero_final * n_runs) if frac_zero_final > 0.5 else 0,
        f"{frac_zero_final:.1%} of seed runs restored a near-zero gate "
        "(neural branch collapsed to convex anchor)",
        severity="info",
    )
    frac_effective_closed = (
        float(np.mean(np.abs(np.array(series.gate_tanh)) < 0.01))
        if series.gate_tanh
        else float("nan")
    )
    if frac_effective_closed > 0.5 and frac_zero_final <= 0.5:
        add_issue(
            issues,
            "gate_effectively_closed",
            f"{frac_effective_closed:.1%} of seed runs ended with |tanh(gate)| < 0.01; "
            "M3 predictions are practically identical to the M0 anchor "
            "(under-training or zero-news-signal early-stop)",
            severity="warning",
            count=round(frac_effective_closed * n_runs),
        )
    return (frac_zero_final, frac_effective_closed)


def _audit_ensemble_dynamics(
    series: TrainingSeries,
    n_runs: int,
    member_collapse_std_threshold: float,
    issues: list[AuditIssue],
) -> None:
    collapsed = (
        int(np.count_nonzero(np.array(series.member_std) < member_collapse_std_threshold))
        if series.member_std
        else 0
    )
    emit(
        issues,
        "tabm_member_collapse",
        collapsed,
        f"{collapsed}/{len(series.member_std)} open-gate seed runs have final member "
        f"log-variance std < {member_collapse_std_threshold} "
        "(effectively closed-gate runs excluded)",
        severity="warning",
    )
    delta_collapsed = (
        int(np.count_nonzero(np.array(series.member_delta_std) < member_collapse_std_threshold))
        if series.member_delta_std
        else 0
    )
    emit(
        issues,
        "tabm_delta_member_collapse",
        delta_collapsed,
        f"{delta_collapsed}/{len(series.member_delta_std)} open-gate seed runs have "
        f"ungated delta_eta member std < {member_collapse_std_threshold} "
        "(effectively closed-gate runs excluded)",
        severity="warning",
    )
    never_improved = (
        int(np.count_nonzero(np.array(series.best_epochs) == 0)) if series.best_epochs else 0
    )
    emit(
        issues,
        "early_stopping_at_step0",
        never_improved if never_improved > 0.5 * len(series.best_epochs) else 0,
        f"{never_improved}/{len(series.best_epochs)} seed runs selected epoch 0 "
        "(validation saw no QLIKE improvement)",
        severity="info",
    )
    zero_grad = (
        int(np.sum(np.abs(np.array(series.step0_gate_grads)) < 1e-15))
        if series.step0_gate_grads
        else 0
    )
    emit(
        issues,
        "gate_grad_zero_step0",
        zero_grad,
        f"{zero_grad}/{n_runs} runs had effectively zero res_gate gradient at step 0",
        severity="warning",
    )


def audit_gate_and_ensemble_health(
    series: TrainingSeries, n_runs: int, member_collapse_std_threshold: float
) -> tuple[list[AuditIssue], float, float]:
    issues: list[AuditIssue] = []
    frac_zero_final, frac_effective_closed = _audit_gate_state(series, n_runs, issues)
    _audit_ensemble_dynamics(series, n_runs, member_collapse_std_threshold, issues)
    return (issues, frac_zero_final, frac_effective_closed)
