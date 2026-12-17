"""Post-model OOF fold reconciliation, requested-period and dev/lockbox overlap audits."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import polars as pl
from vol_core.audit import add_issue, emit, issue
from vol_core.values import coerce_date, hashable_key, parse_iso_date

from vol_eval.audits.common import SPLIT_NAMES, fold_record_split, split_frames

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vol_core.audit import AuditIssue


def _collect_oof_fold_dates(sub: pl.DataFrame) -> dict[Any, list[dt.date]]:
    by_fold: dict[Any, list[dt.date]] = {}
    for row in sub.iter_rows(named=True):
        d = coerce_date(row.get("session_date"))
        if d is not None:
            by_fold.setdefault(hashable_key(row.get("fold_id")), []).append(d)
    return by_fold


def _index_fold_records(records: Sequence[object]) -> dict[Any, Mapping[str, Any]]:
    """Index fold records by ``fold_id``.

    Non-object rows and duplicate ``fold_id`` values are rejected by
    ``fold_audit.audit_fold_isolation`` on the same ``walk.fold_records``; a
    record without ``fold_id`` leaves its OOF rows unmatched (``*_oof_fold_extra``).
    """
    return {
        hashable_key(rec["fold_id"]): rec
        for raw_rec in records
        if isinstance(raw_rec, Mapping)
        and (rec := cast("Mapping[str, Any]", raw_rec)).get("fold_id") is not None
    }


def _reconcile_fold_membership(
    rec_map: Mapping[Any, Mapping[str, Any]],
    oof_by_fold: Mapping[Any, list[dt.date]],
    split_name: str,
    issues: list[AuditIssue],
) -> None:
    missing = sorted(set(rec_map) - set(oof_by_fold), key=str)
    extra = sorted(set(oof_by_fold) - set(rec_map), key=str)
    emit(
        issues,
        f"{split_name}_oof_fold_missing",
        len(missing),
        f"{split_name} fold_records contain folds with zero OOF rows",
        examples=[str(x) for x in missing[:5]],
    )
    emit(
        issues,
        f"{split_name}_oof_fold_extra",
        len(extra),
        f"{split_name} OOF contains fold_id values absent from fold_records",
        examples=[str(x) for x in extra[:5]],
    )


def _reconcile_fold_test_years(
    rec_map: Mapping[Any, Mapping[str, Any]],
    oof_by_fold: Mapping[Any, list[dt.date]],
    split_name: str,
    issues: list[AuditIssue],
) -> None:
    mismatch = 0
    mismatch_examples: list[str] = []
    invalid: list[str] = []
    for fid in sorted(set(rec_map) & set(oof_by_fold), key=str):
        exp_raw = rec_map[fid].get("test_years")
        if not isinstance(exp_raw, list):
            invalid.append(f"fold {fid}: test_years is not a list")
            continue
        parsed = [parse_iso_date(x) for x in cast("list[object]", exp_raw)]
        if any(d is None for d in parsed):
            invalid.append(f"fold {fid}: test_years contains invalid ISO dates")
            continue
        exp_dates = [d for d in parsed if d is not None]
        got = oof_by_fold[fid]
        if sorted(got) != sorted(exp_dates) or len(got) != len(exp_dates):
            mismatch += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append(
                    f"fold {fid}: oof={len(got)} rows fold_record={len(exp_dates)}"
                )
    emit(
        issues,
        f"{split_name}_invalid_fold_record_test_years",
        len(invalid),
        f"{split_name} fold_records contain malformed test_years entries",
        examples=invalid[:5],
    )
    emit(
        issues,
        f"{split_name}_oof_fold_mismatch",
        mismatch,
        f"{split_name} OOF rows/dates do not match fold_records test blocks",
        examples=mismatch_examples,
    )


def audit_oof_fold_reconciliation(
    oof: pl.DataFrame, fold_records: Sequence[object]
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    for split_name in SPLIT_NAMES:
        sub = oof.filter(pl.col("split") == split_name)
        if sub.height == 0:
            continue
        records: list[object] = []
        for raw_r in fold_records:
            split = fold_record_split(raw_r)
            if split is not None and split != split_name:
                continue
            records.append(raw_r)
        if not records:
            add_issue(
                issues,
                f"{split_name}_oof_missing_fold_records",
                f"{split_name} OOF has rows but no matching fold_records",
            )
            continue
        oof_by_fold = _collect_oof_fold_dates(sub)
        rec_map = _index_fold_records(records)
        _reconcile_fold_membership(rec_map, oof_by_fold, split_name, issues)
        _reconcile_fold_test_years(rec_map, oof_by_fold, split_name, issues)
    return issues


def audit_split_date_range(
    oof: pl.DataFrame, split_name: str, period: tuple[str, str] | None
) -> list[AuditIssue]:
    if period is None:
        return []
    sub = oof.filter(pl.col("split") == split_name)
    if sub.height == 0:
        return []
    try:
        start = dt.date.fromisoformat(period[0])
        end = dt.date.fromisoformat(period[1])
    except (TypeError, ValueError, IndexError):
        return [
            issue(
                f"{split_name}_invalid_requested_period",
                "error",
                1,
                f"Invalid requested {split_name} period: {period!r}",
            )
        ]
    bad = 0
    examples: list[str] = []
    for raw in sub.get_column("session_date").to_list():
        d = coerce_date(raw)
        if d is None or d < start or d > end:
            bad += 1
            if len(examples) < 5:
                examples.append(str(raw))
    if bad:
        return [
            issue(
                f"{split_name}_oof_outside_requested_period",
                "error",
                bad,
                f"{split_name} OOF rows fall outside requested {start}..{end}",
                examples,
            )
        ]
    return []


def audit_dev_lockbox_overlap(oof: pl.DataFrame) -> list[AuditIssue]:
    """Flag sessions scored in both the dev and the lockbox OOF split."""
    splits = split_frames(oof)
    overlap = set(splits["dev"]["session_date"].to_list()) & set(
        splits["lockbox"]["session_date"].to_list()
    )
    issues: list[AuditIssue] = []
    emit(
        issues,
        "dev_lockbox_oof_overlap",
        len(overlap),
        f"{len(overlap)} sessions appear in both dev and lockbox OOF",
    )
    return issues
