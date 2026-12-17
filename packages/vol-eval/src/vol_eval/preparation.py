"""Preparation stage: bronze verification, silver QA, gold panel, train reload gates."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import polars as pl
from vol_core.hashing import sha256_file
from vol_core.values import coerce_date, json_safe
from vol_data.calendar import UTC, session_frame, session_schedule
from vol_data.io import LakePaths, is_sha256_hex, write_json_atomic, write_parquet_atomic
from vol_data.lake import bronze_paths, gold_paths, silver_paths
from vol_data.quality import DataQualityError, audit_bars, audit_cboe, audit_news
from vol_data.schemas import MarketDataCollection
from vol_features.panel_builder import build_volatility_panel
from vol_features.panel_schema import DEFAULT_NEWS_WINDOW_HOURS

from vol_eval.audits import audit_gold_panel
from vol_eval.causality_gate import assert_causal_prefix_invariance
from vol_eval.config import PipelineError, RunConfig
from vol_eval.folds import analysis_eligible_panel
from vol_eval.preparation_checks import (
    check_bronze_provenance,
    check_panel_config,
    check_panel_schema,
    check_report_gates,
)
from vol_eval.preparation_io import (
    load_source_metadata,
    read_bronze_frames,
    read_source_metadata,
    trim_bronze_cboe,
    validate_bronze_bars,
    verify_bronze_files,
)

if TYPE_CHECKING:
    from pathlib import Path

    from vol_data.calendar import SessionInfo
    from vol_data.lake import SilverPaths
    from vol_data.quality import DataQualityReport

    from vol_eval.audits.common import PanelAuditResult


@dataclass(frozen=True, slots=True)
class PreparedArtifacts:
    panel: pl.DataFrame
    pre_model_report: dict[str, Any]
    quality_reports: dict[str, Any]
    causal_report: dict[str, Any]
    panel_qa: PanelAuditResult
    coverage: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BronzeInputs:
    bars: pl.DataFrame
    news: pl.DataFrame
    cboe: pl.DataFrame
    sessions: list[SessionInfo]
    now_utc: dt.datetime
    source_meta: dict[str, Any]
    bronze_hashes: dict[str, str]


@dataclass(frozen=True, slots=True)
class SilverOutputs:
    bars: pl.DataFrame
    news: pl.DataFrame
    cboe: pl.DataFrame
    rep_bars: DataQualityReport
    rep_news: DataQualityReport
    rep_cboe: DataQualityReport
    quarantined_rows: int
    quarantined_examples: list[dict[str, Any]]
    collection_valid: bool


def load_bronze_inputs(root: Path, cfg: RunConfig, now_utc: dt.datetime | None) -> BronzeInputs:
    cfg.validate()
    LakePaths(root).ensure()
    bronze_hashes, bars_path, news_path, cboe_path = verify_bronze_files(root, cfg)
    source_meta = load_source_metadata(bronze_paths(root, cfg.entity_id)["source"], cfg.entity_id)
    bars_bronze, news_bronze, cboe_bronze = read_bronze_frames(bars_path, news_path, cboe_path)
    bars_bronze, bar_min_date, bar_max_date = validate_bronze_bars(bars_bronze)
    cboe_bronze = trim_bronze_cboe(cboe_bronze, bar_min_date, bar_max_date)
    sessions = session_schedule(bar_min_date, bar_max_date)
    if not sessions:
        raise PipelineError("No XNYS sessions in bronze bar date range")
    now_eff = now_utc or dt.datetime.now(UTC)
    return BronzeInputs(
        bars=bars_bronze,
        news=news_bronze,
        cboe=cboe_bronze,
        sessions=sessions,
        now_utc=now_eff,
        source_meta=source_meta,
        bronze_hashes=bronze_hashes,
    )


def run_silver_quality_gates(inputs: BronzeInputs, cfg: RunConfig) -> SilverOutputs:
    silver_bars, rep_bars, quarantined_bars = audit_bars(
        inputs.bars,
        inputs.sessions,
        entity_id=cfg.entity_id,
        min_median_daily_volume=cfg.min_median_daily_volume,
        now_utc=inputs.now_utc,
    )
    silver_news, rep_news = audit_news(inputs.news, inputs.sessions, now_utc=inputs.now_utc)
    silver_cboe, rep_cboe = audit_cboe(inputs.cboe, inputs.sessions)
    base_cols = ["entity_id", "ts_utc", "session_date", "open", "high", "low", "close", "volume"]
    cboe_max_date = silver_cboe.get_column("session_date").max() if silver_cboe.height else None
    if cboe_max_date is None or silver_bars.height == 0:
        coll_valid = False
    else:
        contract_bars = silver_bars.filter(pl.col("session_date") <= cboe_max_date)
        coll_valid = MarketDataCollection.is_valid(
            {"bars": contract_bars.select(base_cols).lazy(), "cboe": silver_cboe.lazy()}
        )
    if not coll_valid:
        rep_bars.add(
            "collection_contract_failed", "error", 1, "MarketDataCollection validation failed"
        )
    for rep in (rep_bars, rep_news, rep_cboe):
        rep.assert_ok()
    return SilverOutputs(
        bars=silver_bars,
        news=silver_news,
        cboe=silver_cboe,
        rep_bars=rep_bars,
        rep_news=rep_news,
        rep_cboe=rep_cboe,
        quarantined_rows=quarantined_bars.height,
        quarantined_examples=quarantined_bars.head(5).to_dicts() if quarantined_bars.height else [],
        collection_valid=coll_valid,
    )


def write_silver_frames(root: Path, entity_id: str, silver: SilverOutputs) -> SilverPaths:
    p = silver_paths(root, entity_id)
    write_parquet_atomic(silver.bars, p["bars"], sort_by=["entity_id", "ts_utc"])
    write_parquet_atomic(silver.news, p["news"], sort_by=["created_at_utc", "article_id"])
    write_parquet_atomic(silver.cboe, p["volatility"], sort_by=["session_date"])
    return p


def coverage_diagnostic(
    panel: pl.DataFrame, silver_news: pl.DataFrame, cfg: RunConfig
) -> dict[str, Any]:
    all_elig = panel.filter(pl.col("model_eligible")).sort("session_date")
    elig = analysis_eligible_panel(panel, data_start=cfg.data_start)
    elig_dates = elig.get_column("session_date").to_list()
    requested_start = dt.date.fromisoformat(cfg.dev_start)
    requested_end = dt.date.fromisoformat(cfg.dev_end)
    first_feasible = elig_dates[cfg.window_days] if len(elig_dates) > cfg.window_days else None
    requested_indices = [
        i for i, d in enumerate(elig_dates) if requested_start <= d <= requested_end
    ]
    skipped = sum(1 for i in requested_indices if i < cfg.window_days)
    feasible_requested = [i for i in requested_indices if i >= cfg.window_days]
    news_has_rows = silver_news.height > 0
    eligible_min = str(elig_dates[0]) if elig_dates else "unknown"
    has_news_arr: npt.NDArray[np.float64] = cast(
        "npt.NDArray[np.float64]",
        panel.get_column("has_news").to_numpy().astype(np.float64),
    )
    scope_start = dt.date.fromisoformat(cfg.data_start)
    pre_scope = all_elig.filter(pl.col("session_date") < scope_start)
    elig_has_news: npt.NDArray[np.bool_] = (
        elig.get_column("has_news").to_numpy().astype(np.float64) > 0.0
    )
    pre_scope_has_news: npt.NDArray[np.bool_] = (
        pre_scope.get_column("has_news").to_numpy().astype(np.float64) > 0.0
    )
    news_indices = [i for i, flag in enumerate(elig_has_news.tolist()) if bool(flag)]
    first_news_idx = news_indices[0] if news_indices else None
    first_news_date = str(elig_dates[first_news_idx]) if first_news_idx is not None else None
    inner_train_gap = cfg.embargo_days + cfg.val_days
    earliest_news_test_idx = (
        max(cfg.window_days, first_news_idx + inner_train_gap + 1)
        if first_news_idx is not None
        else None
    )
    earliest_news_test_date = (
        str(elig_dates[earliest_news_test_idx])
        if earliest_news_test_idx is not None and earliest_news_test_idx < len(elig_dates)
        else None
    )
    earliest_news_label = (
        earliest_news_test_date
        if earliest_news_test_date is not None
        else "beyond current eligible data"
    )
    news_feasibility_note = (
        f"First eligible news session is {first_news_date}; with "
        f"embargo+val={inner_train_gap} sessions the earliest test date whose inner train "
        f"contains news is {earliest_news_label}."
        if first_news_date is not None
        else "No eligible session contains news yet."
    )
    scope_note = f"Modeling scope starts at {scope_start}."
    if pre_scope.height > 0 and elig.height > 0:
        scope_note += (
            f" Excluded {pre_scope.height} eligible rows before {scope_start} because news"
            f" coverage before the configured recent-data scope is structurally incomplete"
            f" ({float(np.mean(~pre_scope_has_news)):.1%} zero-news days pre-scope vs"
            f" {float(np.mean(~elig_has_news)):.1%} in scope)."
        )
    return {
        "n_sessions_total": panel.height,
        "n_eligible_rows": all_elig.height,
        "data_start": cfg.data_start,
        "n_eligible_rows_excluded_pre_scope": pre_scope.height,
        "pre_scope_zero_news_fraction": float(cast("float", np.mean(~pre_scope_has_news)))
        if pre_scope.height > 0
        else None,
        "analysis_eligible_rows": elig.height,
        "eligible_date_min": eligible_min,
        "eligible_date_max": str(elig_dates[-1]) if elig_dates else None,
        "analysis_zero_news_fraction": float(cast("float", np.mean(~elig_has_news)))
        if elig.height > 0
        else None,
        "n_news_rows": silver_news.height,
        "news_date_min": str(silver_news.get_column("created_at_utc").min())
        if news_has_rows
        else None,
        "news_date_max": str(silver_news.get_column("created_at_utc").max())
        if news_has_rows
        else None,
        "panel_sessions_with_news": int((panel.get_column("has_news") > 0.0).sum()),
        "panel_zero_news_fraction": float(cast("float", np.mean(has_news_arr == 0.0)))
        if panel.height > 0
        else None,
        "n_eligible_sessions_with_news": len(news_indices),
        "first_eligible_news_session_date": first_news_date,
        "inner_train_to_test_gap_sessions": inner_train_gap,
        "earliest_test_date_with_news_in_inner_train": earliest_news_test_date,
        "news_in_inner_train_feasible": earliest_news_test_date is not None,
        "window_days": cfg.window_days,
        "requested_dev_start": cfg.dev_start,
        "requested_dev_end": cfg.dev_end,
        "first_feasible_test_date_for_window": str(first_feasible)
        if first_feasible is not None
        else None,
        "warmup_skipped_requested_days": skipped,
        "warmup_feasible": bool(feasible_requested),
        "note": (
            f"{scope_note} "
            f"A fixed W={cfg.window_days} trading-day window "
            f"needs {cfg.window_days} prior eligible sessions; "
            f"with eligible history starting {eligible_min} "
            f"the first full-window test date is {first_feasible}. "
            f"Requested dev period {cfg.dev_start}..{cfg.dev_end}: "
            f"start dates before the first feasible fold "
            f"are skipped and reported here (never fabricated). "
            f"{news_feasibility_note}"
        ),
    }


def quality_report_payload(
    silver: SilverOutputs, *, paths: SilverPaths, gold_panel_path: Path
) -> dict[str, Any]:
    return {
        "collection_contract_valid": silver.collection_valid,
        "bars": silver.rep_bars.to_dict(),
        "news": silver.rep_news.to_dict(),
        "cboe": silver.rep_cboe.to_dict(),
        "rows_quarantined_bars": silver.quarantined_rows,
        "quarantined_bar_examples": silver.quarantined_examples,
        "silver_hashes": {
            "bars": sha256_file(paths["bars"]),
            "news": sha256_file(paths["news"]),
            "cboe": sha256_file(paths["volatility"]),
            "gold_panel": sha256_file(gold_panel_path),
        },
    }


def load_verified_panel(root: Path, cfg: RunConfig) -> tuple[pl.DataFrame, dict[str, Any]]:
    g = gold_paths(root, cfg.entity_id)
    if not g["panel"].exists() or not g["pre_model_report"].exists():
        raise PipelineError("Gold panel/pre-model report missing; run prepare first.")
    try:
        loaded = cast("object", json.loads(g["pre_model_report"].read_text(encoding="utf-8")))
    except Exception as exc:
        raise PipelineError(f"Cannot read pre-model report: {exc}") from exc
    if not isinstance(loaded, dict):
        raise PipelineError("Pre-model report is not a JSON object")
    report: dict[str, Any] = {str(k): v for k, v in cast("dict[object, object]", loaded).items()}
    check_panel_config(report, cfg)
    quality_reports_obj: object = report.get("quality_reports")
    quality_reports_map = (
        cast("dict[str, Any]", quality_reports_obj)
        if isinstance(quality_reports_obj, dict)
        else None
    )
    silver_hashes_obj: object = (
        quality_reports_map.get("silver_hashes") if quality_reports_map is not None else None
    )
    silver_hashes_map = (
        cast("dict[str, Any]", silver_hashes_obj) if isinstance(silver_hashes_obj, dict) else None
    )
    expected_panel_hash: object = (
        silver_hashes_map.get("gold_panel") if silver_hashes_map is not None else None
    )
    if not is_sha256_hex(expected_panel_hash):
        raise PipelineError(
            "Pre-model report is missing quality_reports.silver_hashes.gold_panel;"
            " re-run prepare to regenerate a verified "
            "panel."
        )
    actual_panel_hash = sha256_file(g["panel"])
    if actual_panel_hash != expected_panel_hash:
        raise PipelineError(
            f"Gold panel file hash does not match the "
            f"pre-model report ({actual_panel_hash[:12]} "
            f"!= {expected_panel_hash[:12]}); re-run "
            f"prepare to regenerate a verified panel."
        )
    check_report_gates(report, cfg)
    check_bronze_provenance(root, cfg, report)
    try:
        panel = pl.read_parquet(g["panel"])
    except Exception as exc:
        raise PipelineError(f"Cannot read prepared gold panel Parquet: {exc}") from exc
    check_panel_schema(panel)
    if panel.height == 0 and ("source" in report or "coverage" in report):
        raise PipelineError(
            "Prepared gold panel is empty despite a full prepare report; re-run prepare."
        )
    return (panel, report)


def load_prepared_for_train(root: Path, cfg: RunConfig) -> tuple[PreparedArtifacts, dict[str, Any]]:
    """Reload gold panel and pre-model report for a train-only invocation."""
    panel, report = load_verified_panel(root, cfg)
    report_bronze_meta: object = report.get("bronze_source_meta")
    source_meta: dict[str, Any]
    if isinstance(report_bronze_meta, dict):
        source_meta = {
            str(k): v for k, v in cast("dict[object, object]", report_bronze_meta).items()
        }
    else:
        loaded_source = read_source_metadata(bronze_paths(root, cfg.entity_id)["source"])
        source_meta = (
            cast("dict[str, Any]", loaded_source)
            if loaded_source
            else {"source": report.get("source", "unknown")}
        )
    if coerce_date(panel.get_column("session_date").min()) is None or (
        coerce_date(panel.get_column("session_date").max()) is None
    ):
        raise PipelineError("Prepared gold panel has no session dates")
    quality_report_val: object = report.get("quality_reports")
    causal_val: object = report.get("causal_prefix_invariance")
    panel_qa_val: object = report.get("panel_qa")
    coverage_val: object = report.get("coverage")
    return (
        PreparedArtifacts(
            panel=panel,
            pre_model_report=report,
            quality_reports=(
                cast("dict[str, Any]", quality_report_val)
                if isinstance(quality_report_val, dict)
                else cast("dict[str, Any]", {})
            ),
            causal_report=(
                cast("dict[str, Any]", causal_val)
                if isinstance(causal_val, dict)
                else cast("dict[str, Any]", {})
            ),
            panel_qa=cast("PanelAuditResult", panel_qa_val),
            coverage=(
                cast("dict[str, Any]", coverage_val)
                if isinstance(coverage_val, dict)
                else cast("dict[str, Any]", {})
            ),
        ),
        source_meta,
    )


def _write_pre_model_artifacts(
    root: Path,
    entity_id: str,
    *,
    pre_model_report: dict[str, Any],
    panel_qa: PanelAuditResult,
    causal_report: dict[str, Any],
    quality_reports: dict[str, Any],
) -> None:
    g = gold_paths(root, entity_id)
    write_json_atomic(g["pre_model_report"], json_safe(pre_model_report))
    write_json_atomic(g["causality_report"], json_safe(causal_report))
    write_json_atomic(g["panel_qa"], json_safe(panel_qa))
    write_json_atomic(silver_paths(root, entity_id)["quality_report"], json_safe(quality_reports))


def prepare_from_bronze(
    root: Path,
    cfg: RunConfig,
    *,
    source: str,
    now_utc: dt.datetime | None = None,
) -> PreparedArtifacts:
    """Stage 1/2: validate bronze via Dataframely+QA, write silver, build & verify gold panel.

    Synthetic bronze is audited as of one week after ``cfg.synthetic_end`` so the
    run is independent of the wall clock; live bronze defaults to the current time.
    """
    if now_utc is None and source == "synthetic":
        as_of = dt.date.fromisoformat(cfg.synthetic_end) + dt.timedelta(days=7)
        now_utc = dt.datetime.combine(as_of, dt.time(), tzinfo=UTC)
    inputs = load_bronze_inputs(root, cfg, now_utc)
    silver = run_silver_quality_gates(inputs, cfg)
    silver_paths = write_silver_frames(root, cfg.entity_id, silver)
    sf = session_frame(inputs.sessions)
    panel = build_volatility_panel(
        silver.bars,
        silver.news,
        silver.cboe,
        sf,
        max_headlines=cfg.max_headlines,
    )
    panel_qa = audit_gold_panel(
        panel,
        bars=silver.bars,
        news=silver.news,
        cboe=silver.cboe,
        max_headlines=cfg.max_headlines,
    )
    if not panel_qa["passed"]:
        errs = [i for i in panel_qa["issues"] if i["severity"] == "error"]
        raise DataQualityError(f"Gold panel pre-model QA failed: {errs}")

    causal_report = assert_causal_prefix_invariance(
        silver.bars,
        silver.news,
        silver.cboe,
        sf,
        n_random_pivots=cfg.causal_pivots,
        seed=cfg.causal_seed,
        builder_kwargs={"max_headlines": cfg.max_headlines},
        original_panel=panel,
    )
    gold_panel_path = gold_paths(root, cfg.entity_id)["panel"]
    write_parquet_atomic(panel, gold_panel_path, sort_by=["session_date"])
    coverage = coverage_diagnostic(panel, silver.news, cfg)
    if (
        not coverage["warmup_feasible"]
        and coverage["first_feasible_test_date_for_window"] is not None
    ):
        silver.rep_bars.stats["warmup_coverage_note"] = coverage["note"]
    quality_reports = quality_report_payload(
        silver, paths=silver_paths, gold_panel_path=gold_panel_path
    )
    pre_model_report = {
        "source": source,
        "entity_id": cfg.entity_id,
        "panel_config": {
            "entity_id": cfg.entity_id,
            "max_headlines": cfg.max_headlines,
            "news_window_hours": DEFAULT_NEWS_WINDOW_HOURS,
        },
        "bronze_source_meta": inputs.source_meta,
        "bronze_hashes": inputs.bronze_hashes,
        "quality_reports": quality_reports,
        "panel_qa": panel_qa,
        "causal_prefix_invariance": causal_report,
        "coverage": coverage,
        "config_hash": cfg.config_hash,
    }
    _write_pre_model_artifacts(
        root,
        cfg.entity_id,
        pre_model_report=pre_model_report,
        panel_qa=panel_qa,
        causal_report=causal_report,
        quality_reports=quality_reports,
    )
    return PreparedArtifacts(
        panel=panel,
        pre_model_report=pre_model_report,
        quality_reports=quality_reports,
        causal_report=causal_report,
        panel_qa=panel_qa,
        coverage=coverage,
    )
