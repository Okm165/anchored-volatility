"""Post-model OOF fold reconciliation, base schema, requested period and date/year audits."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import polars as pl
from vol_core.audit import add_issue, emit, issue
from vol_core.validation import missing_columns
from vol_core.values import coerce_date, coerce_int, hashable_key, parse_iso_date
from vol_models.neural.text_config import MAX_CHRONO_CHECKPOINT_YEAR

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


def _index_fold_records(
    records: Sequence[object], split_name: str, issues: list[AuditIssue]
) -> dict[Any, Mapping[str, Any]]:
    rec_map: dict[Any, Mapping[str, Any]] = {}
    duplicate_ids: list[str] = []
    malformed: list[str] = []
    for idx, raw_rec in enumerate(records):
        if not isinstance(raw_rec, Mapping):
            malformed.append(f"row {idx}: not an object")
            continue
        rec = cast("Mapping[str, Any]", raw_rec)
        if rec.get("fold_id") is None:
            malformed.append(f"row {idx}: missing fold_id")
            continue
        fid = hashable_key(rec["fold_id"])
        if fid in rec_map:
            duplicate_ids.append(str(rec["fold_id"]))
        rec_map[fid] = rec
    emit(
        issues,
        f"{split_name}_invalid_fold_record_entries",
        len(malformed),
        f"{split_name} fold_records contain malformed entries",
        examples=malformed[:5],
    )
    emit(
        issues,
        f"{split_name}_duplicate_fold_records",
        len(duplicate_ids),
        f"{split_name} fold_records contain duplicate fold_id entries",
        examples=sorted(set(duplicate_ids))[:5],
    )
    return rec_map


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
    if oof.height == 0:
        return issues
    missing = missing_columns(oof.columns, {"split", "session_date", "fold_id"})
    if missing:
        return [
            issue(
                "oof_missing_fold_columns",
                "error",
                len(missing),
                f"OOF missing columns required for fold reconciliation: {missing}",
            )
        ]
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
        rec_map = _index_fold_records(records, split_name, issues)
        _reconcile_fold_membership(rec_map, oof_by_fold, split_name, issues)
        _reconcile_fold_test_years(rec_map, oof_by_fold, split_name, issues)
    return issues


def audit_split_date_range(
    oof: pl.DataFrame, split_name: str, period: tuple[str, str] | None
) -> list[AuditIssue]:
    if period is None or oof.height == 0:
        return []
    if "split" not in oof.columns or "session_date" not in oof.columns:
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


def audit_oof_base(oof: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if oof.height == 0:
        add_issue(issues, "empty_oof", "OOF frame is empty")
        return issues
    required = [
        "split",
        "session_date",
        "fold_id",
        "test_year",
        "ckpt_year",
        "y_rv",
        "vix_lag1",
        "has_news",
        "pred_anchor",
        "pred_net",
    ]
    missing = [c for c in required if c not in oof.columns]
    emit(
        issues,
        "missing_oof_columns",
        len(missing),
        f"OOF frame is missing required columns: {missing}",
    )
    if "split" in oof.columns:
        if oof.schema.get("split") != pl.String:
            emit(
                issues,
                "invalid_oof_split_labels",
                oof.height,
                "OOF split column must contain string labels 'dev'/'lockbox'",
            )
        else:
            emit(
                issues,
                "invalid_oof_split_labels",
                oof.filter(
                    pl.col("split").is_null() | ~pl.col("split").is_in(["dev", "lockbox"])
                ).height,
                "OOF rows have split labels other than 'dev'/'lockbox'",
            )
    if "session_date" in oof.columns:
        if oof.schema.get("session_date") != pl.Date:
            emit(
                issues,
                "invalid_oof_session_date_dtype",
                oof.height,
                "OOF session_date column must be Date",
            )
        else:
            emit(
                issues,
                "null_oof_session_dates",
                oof.filter(pl.col("session_date").is_null()).height,
                "OOF session_date contains null values",
            )
    return issues


def _audit_split_date_and_year_fields(
    sub: pl.DataFrame, split_name: str, issues: list[AuditIssue]
) -> None:
    if sub.height == 0:
        return
    sub_dates = sub.get_column("session_date")
    emit(
        issues,
        f"{split_name}_duplicate_oof_dates",
        int(sub_dates.is_duplicated().sum()),
        f"{split_name} duplicated session_date predictions",
    )
    if not sub_dates.is_sorted():
        add_issue(
            issues,
            f"{split_name}_oof_date_order",
            f"{split_name} OOF session_date is not sorted",
            severity="warning",
        )
    bad_dates = bad_years = bad_ckpts = 0
    examples: list[str] = []
    for row in sub.iter_rows(named=True):
        d = coerce_date(row.get("session_date"))
        if d is None:
            bad_dates += 1
            continue
        if "test_year" in sub.columns and coerce_int(row.get("test_year")) != d.year:
            bad_years += 1
            if len(examples) < 5:
                examples.append(f"{d}: test_year={row.get('test_year')} expected={d.year}")
        if "ckpt_year" in sub.columns:
            expected = min(d.year - 1, MAX_CHRONO_CHECKPOINT_YEAR)
            if coerce_int(row.get("ckpt_year")) != expected:
                bad_ckpts += 1
                if len(examples) < 5:
                    examples.append(f"{d}: ckpt_year={row.get('ckpt_year')} expected={expected}")
    emit(
        issues,
        f"{split_name}_oof_invalid_dates",
        bad_dates,
        f"{split_name} OOF contains non-date session_date values",
    )
    emit(
        issues,
        f"{split_name}_oof_test_year_mismatch",
        bad_years,
        f"{split_name} OOF test_year does not match session_date calendar year",
        examples=examples,
    )
    emit(
        issues,
        f"{split_name}_oof_checkpoint_year_mismatch",
        bad_ckpts,
        f"{split_name} OOF ckpt_year does not equal min(test_year-1, 2024)",
        examples=examples,
    )


def audit_oof_dates(oof: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if "session_date" not in oof.columns or "split" not in oof.columns or oof.height == 0:
        return issues
    if oof.schema.get("split") != pl.String or oof.schema.get("session_date") != pl.Date:
        return issues
    splits = split_frames(oof)
    for split_name in SPLIT_NAMES:
        _audit_split_date_and_year_fields(splits[split_name], split_name, issues)
    overlap = set(splits["dev"]["session_date"].to_list()) & set(
        splits["lockbox"]["session_date"].to_list()
    )
    if overlap:
        add_issue(
            issues,
            "dev_lockbox_oof_overlap",
            f"{len(overlap)} sessions appear in both dev and lockbox OOF",
            count=len(overlap),
        )
    return issues
