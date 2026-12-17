"""Evaluation metrics, MCS, rolling-fold geometry, verdict logic and synthetic end-to-end."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
from vol_data.calendar import session_schedule
from vol_eval.audits import (
    audit_training_diagnostics,
    seed_variance_diagnostics,
)
from vol_eval.diagnostics import (
    calibration_diagnostics,
    per_year_metrics,
    regime_slice_metrics,
)
from vol_eval.fold_audit import audit_fold_isolation
from vol_eval.inference import model_confidence_set
from vol_eval.losses import patton_qlike, qlike_loss_matrix
from vol_eval.pipeline import (
    MODEL_NAMES,
    RunConfig,
    build_rolling_folds,
    canonical_json,
    compute_verdict,
    evaluate_oof_split,
    run_end_to_end,
)

# ---------------------------------------------------------------------------
# QLIKE / MCS / slices / calibration
# ---------------------------------------------------------------------------


def test_qlike_loss_matrix_and_validation() -> None:
    y = np.array([1e-4, 2e-4, 5e-4])
    preds = {"anchor": y * 1.2, "net": y.copy()}
    names, mat = qlike_loss_matrix(y, preds, ["net", "anchor"])
    assert names == ["net", "anchor"]
    assert mat.shape == (3, 2)
    assert np.allclose(mat[:, 0], 0.0, atol=1e-15)
    assert np.all(mat[:, 1:] > 0.0)
    with pytest.raises(ValueError):
        patton_qlike(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        patton_qlike(np.array([1.0]), np.array([np.nan]))
    with pytest.raises(ValueError):
        patton_qlike(np.array([1.0, 2.0]), np.array([1.0]))


def test_mcs_excludes_dominating_worse_model_and_is_deterministic() -> None:
    rng = np.random.default_rng(42)
    T = 320
    common = rng.gamma(3.0, 0.2, size=T)
    m0 = common * 1.5 + rng.gamma(2.0, 0.1, size=T) + 0.2
    m1 = common + rng.gamma(2.0, 0.05, size=T)
    m2 = common + rng.gamma(2.0, 0.05, size=T)
    losses = np.column_stack([m0, m1, m2])
    r1 = model_confidence_set(losses, ["A", "B", "C"], size=0.10, reps=300, block_size=10, seed=42)
    r2 = model_confidence_set(losses, ["A", "B", "C"], size=0.10, reps=300, block_size=10, seed=42)
    assert "A" not in r1.included and "A" in r1.excluded
    assert set(r1.included) == {"B", "C"}
    assert r1.pvalues["A"] < r1.pvalues["B"]
    assert r1.included == r2.included and r1.pvalues == r2.pvalues
    assert r1.size == 0.10 and r1.reps == 300 and r1.block_size == 10 and r1.bootstrap == "cbb"
    with pytest.raises(ValueError):
        model_confidence_set(np.array([[1.0, np.nan], [1.0, 2.0], [1.0, 3.0]]), ["A", "B"], reps=10)
    with pytest.raises(ValueError):
        model_confidence_set(losses, ["A", "B"], reps=10)


def test_regime_slices_and_calibration_diagnostics() -> None:
    rng = np.random.default_rng(1)
    vix = np.linspace(10.0, 40.0, 100)
    losses = {
        "anchor": np.where(vix >= np.quantile(vix, 0.75), 2.0, 1.0),
        "net": np.ones(100),
    }
    slices = regime_slice_metrics(losses, vix)
    assert slices["n_total"] == 100 and slices["n_high_vix"] == 25 and slices["n_calm"] == 25
    assert slices["n_low_vix"] == 25
    assert slices["models"]["anchor"]["high_vix_qlike"] == pytest.approx(2.0)
    assert slices["models"]["anchor"]["calm_qlike"] == pytest.approx(1.0)
    assert slices["models"]["net"]["high_vix_qlike"] == pytest.approx(1.0)
    assert slices["models"]["anchor"]["high_vix_mean_loss_share"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        regime_slice_metrics({"anchor": np.ones(10)}, vix)

    y = np.abs(rng.normal(1e-4, 1e-5, size=60)) + 1e-5
    perfect = calibration_diagnostics(
        y, y, [f"2024-01-{(i % 28) + 1:02d}" for i in range(60)], model_name="perfect"
    )
    assert perfect["mean_qlike"] == pytest.approx(0.0, abs=1e-15)
    assert perfect["mean_ratio_y_over_h"] == pytest.approx(1.0)
    assert perfect["anomalies"] == []
    under = calibration_diagnostics(y, y / 100.0, model_name="under")
    assert any("underprediction" in a for a in under["anomalies"])
    assert under["mean_ratio_y_over_h"] == pytest.approx(100.0)
    over = calibration_diagnostics(y, y * 100.0, model_name="over")
    assert any("overprediction" in a for a in over["anomalies"])
    assert over["mean_ratio_y_over_h"] == pytest.approx(0.01)
    # Loss concentration anomaly: one day has a giant loss
    y2 = np.full(100, 1e-4)
    h2 = np.full(100, 1e-4)
    h2[0] = 1e-8
    conc = calibration_diagnostics(y2, h2, model_name="conc")
    assert any("loss concentration" in a for a in conc["anomalies"])
    assert conc["top5_loss_share"] > 0.5
    assert len(conc["worst_days"]) == 5
    # per-year metrics
    dates = ["2024-01-02"] * 30 + ["2025-01-02"] * 30
    yy = np.concatenate([y[:30] * 0 + 1e-4, y[:30] * 0 + 2e-4])
    pyr = per_year_metrics(dates, yy, {"anchor": yy, "net": yy * 0.9})
    assert set(pyr.keys()) == {"2024", "2025"}
    assert pyr["2024"]["anchor"] == 0.0 and pyr["2025"]["anchor"] == 0.0
    assert pyr["2024"]["net"] > 0.0
    with pytest.raises(ValueError):
        calibration_diagnostics(np.array([1.0, 2.0]), np.array([1.0]))


# ---------------------------------------------------------------------------
# Post-model diagnostics
# ---------------------------------------------------------------------------


def test_seed_variance_and_training_anomaly_diagnostics() -> None:
    from tests.helpers import cross_attention_diag

    same = np.ones((4, 20)) * 1e-4
    res = seed_variance_diagnostics(same)
    assert any("zero seed diversity" in a for a in res["anomalies"])
    diverse = np.stack([np.full(20, 1e-4) * (1 + 0.1 * s) for s in range(4)], axis=0)
    res2 = seed_variance_diagnostics(diverse)
    assert res2["mean_seed_cv"] > 0.0 and res2["anomalies"] == []
    assert seed_variance_diagnostics(np.empty((0, 0)))["n_seeds"] == 0

    clean_diag = cross_attention_diag()
    rep = audit_training_diagnostics([clean_diag])
    assert rep["passed"] is True and rep["summary"]["n_seed_runs"] == 1
    bad_nan = cross_attention_diag(nan_detected=True)
    rep_nan = audit_training_diagnostics([bad_nan])
    assert rep_nan["passed"] is False
    assert any(i["code"] == "training_nan" and i["severity"] == "error" for i in rep_nan["issues"])
    bad_finite = cross_attention_diag(best_val_qlike=float("nan"))
    rep_finite = audit_training_diagnostics([bad_finite])
    assert rep_finite["passed"] is False
    assert any(i["code"] == "nonfinite_training_diagnostics" for i in rep_finite["issues"])
    bad_parity = cross_attention_diag(step0_anchor_max_rel_diff=1e-2)
    rep_parity = audit_training_diagnostics([bad_parity])
    assert rep_parity["passed"] is False
    assert any(i["code"] == "step0_anchor_parity_drift" for i in rep_parity["issues"])
    bad_hist = cross_attention_diag(val_history=[0.2, 0.1])
    rep_hist = audit_training_diagnostics([bad_hist])
    assert any(i["code"] == "val_history_length_mismatch" for i in rep_hist["issues"])
    assert audit_training_diagnostics([])["n_seed_runs"] == 0


# ---------------------------------------------------------------------------
# Rolling fold geometry (incl. 2016->2018 coverage gap)
# ---------------------------------------------------------------------------


def test_rolling_fold_geometry_year_splitting_and_checkpoints() -> None:
    sessions = session_schedule("2021-01-01", "2026-12-31")
    dates = [s.session_date for s in sessions]
    cfg = RunConfig()
    dev_folds, dev_meta = build_rolling_folds(
        dates, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end, starting_fold_id=0
    )
    lock_folds, lock_meta = build_rolling_folds(
        dates,
        cfg,
        split="lockbox",
        start_date=cfg.lockbox_start,
        end_date=cfg.lockbox_end,
        starting_fold_id=len(dev_folds),
    )
    assert len(dev_folds) >= 15 and len(lock_folds) >= 24
    assert (
        dev_meta["first_feasible_date"] is not None
        and dev_meta["first_feasible_date"] >= cfg.dev_start
    )
    assert (
        lock_meta["first_feasible_date"] is not None
        and lock_meta["first_feasible_date"] >= cfg.lockbox_start
    )
    assert dev_folds[0].fold_id == 0 and lock_folds[0].fold_id == len(dev_folds)
    cut = cfg.window_days - cfg.embargo_days - cfg.val_days
    assert cut == 478
    for f in dev_folds + lock_folds:
        assert len(f.train_idx) == cut
        assert len(f.embargo_idx) == cfg.embargo_days
        assert len(f.val_idx) == cfg.val_days
        assert len(f.test_idx) <= cfg.refit_step
        assert f.embargo_idx[0] == f.train_idx[-1] + 1
        assert f.val_idx[0] == f.embargo_idx[-1] + 1
        assert f.test_idx[0] == f.val_idx[-1] + 1
        assert f.window_start == f.train_idx[0]
        assert f.window_end == f.test_idx[0]
        # Every test block stays inside a single calendar year (ChronoBERT checkpoint integrity)
        years = {d.year for d in f.test_dates}
        assert len(years) == 1
        year = next(iter(years))
        assert f.test_year == year
        assert f.ckpt_year == min(year - 1, 2024)
        if f.split == "dev":
            assert cfg.dev_start <= str(f.test_dates[0]) <= cfg.dev_end
        else:
            assert cfg.lockbox_start <= str(f.test_dates[0]) <= cfg.lockbox_end
        # Min/max window indices never predate index 0 and test end within data
        assert f.train_idx[0] >= 0 and f.test_end <= len(dates)
    # All dev test rows cover every eligible date from the first feasible date to dev_end
    # exactly once
    covered = [d for f in dev_folds for d in f.test_dates]
    assert len(covered) == len(set(covered))
    assert covered == sorted(covered)


def test_2016_start_with_w1000_cannot_cover_2018_and_reports_warmup_gap() -> None:
    sessions = session_schedule("2016-01-01", "2022-12-31")
    dates = [s.session_date for s in sessions]
    cfg = RunConfig(
        data_start="2016-01-01",
        window_days=1000,
        dev_start="2018-01-01",
        dev_end="2018-12-31",
        lockbox_start="2019-01-01",
        lockbox_end="2019-12-31",
    )
    folds, meta = build_rolling_folds(
        dates, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end
    )
    # A fixed W=1000 rolling window cannot produce ANY 2018 prediction from a 2016-01 start:
    # the 1000th prior session only occurs in late 2019.
    assert folds == []
    assert meta["first_feasible_index"] is None
    lock_folds, lock_meta = build_rolling_folds(
        dates, cfg, split="lockbox", start_date=cfg.lockbox_start, end_date=cfg.lockbox_end
    )
    # With 2016-01 start, the 1000th prior session occurs only in late Dec 2019: at most a tiny
    # year-end lockbox stub is feasible, and never any 2018/early-2019 rows.
    assert (
        lock_meta["first_feasible_date"] is not None
        and lock_meta["first_feasible_date"] >= "2019-12-01"
    )
    assert all(
        dt.date(2019, 12, 1) <= d <= dt.date(2019, 12, 31) for f in lock_folds for d in f.test_dates
    )
    assert sum(len(f.test_dates) for f in lock_folds) <= 22
    # Extending into 2020 yields folds only after full history is available, with the
    # skipped warmup rows explicitly reported rather than fabricated.
    cfg2 = RunConfig(
        data_start="2016-01-01",
        window_days=1000,
        dev_start="2018-01-01",
        dev_end="2020-12-31",
        lockbox_start="2021-01-01",
        lockbox_end="2021-12-31",
    )
    folds2, meta2 = build_rolling_folds(
        dates, cfg2, split="dev", start_date=cfg2.dev_start, end_date=cfg2.dev_end
    )
    assert len(folds2) > 0
    assert meta2["first_feasible_date"] is not None and meta2["first_feasible_date"] >= "2019-12-01"
    assert meta2["skipped_warmup_rows"] > 0
    assert all(f.test_dates[0] >= dt.date(2019, 12, 1) for f in folds2)
    assert all(d >= dt.date(2019, 12, 1) for f in folds2 for d in f.test_dates)


def test_rolling_geometry_validation_and_fold_isolation_audit() -> None:
    dates = [s.session_date for s in session_schedule("2018-01-01", "2025-12-31")]
    bad_cfg = RunConfig(window_days=300, val_days=200, embargo_days=22, min_train_days=100)
    with pytest.raises(ValueError):
        build_rolling_folds(
            dates, bad_cfg, split="dev", start_date="2024-01-01", end_date="2024-12-31"
        )
    cfg = RunConfig(
        window_days=300, val_days=30, embargo_days=10, min_train_days=100, refit_step=21
    )
    folds, _ = build_rolling_folds(
        dates, cfg, split="dev", start_date="2024-01-01", end_date="2024-06-30"
    )
    records = [
        {
            "fold_id": f.fold_id,
            "train_idx": list(f.train_idx),
            "embargo_idx": list(f.embargo_idx),
            "val_idx": list(f.val_idx),
            "test_idx": list(f.test_idx),
            "test_checkpoint_year": f.ckpt_year,
            "test_years": [str(d) for d in f.test_dates],
        }
        for f in folds
    ]
    rep = audit_fold_isolation(records, window_days=300, embargo_days=10, val_days=30)
    assert rep["passed"] is True and rep["folds_checked"] == len(folds)
    # Mutate: wrong checkpoint year -> caught
    bad = json.loads(json.dumps(records))
    bad[0]["test_checkpoint_year"] += 1
    assert (
        audit_fold_isolation(bad, window_days=300, embargo_days=10, val_days=30)["passed"] is False
    )
    # Mutate: test spans two years -> caught
    bad2 = json.loads(json.dumps(records))
    bad2[0]["test_years"] = [
        f"{bad2[0]['test_years'][0][:4]}-12-31",
        f"{int(bad2[0]['test_years'][0][:4]) + 1}-01-02",
    ]
    assert (
        audit_fold_isolation(bad2, window_days=300, embargo_days=10, val_days=30)["passed"] is False
    )
    # Mutate: overlapping/out-of-order test blocks -> caught
    bad_overlap = json.loads(json.dumps(records))
    bad_overlap.append({**bad_overlap[0], "fold_id": 999})
    assert (
        audit_fold_isolation(bad_overlap, window_days=300, embargo_days=10, val_days=30)["passed"]
        is False
    )
    # Mutate: test block longer than refit_step -> caught
    over_refit = audit_fold_isolation(
        records, window_days=300, embargo_days=10, val_days=30, refit_step=1
    )
    assert over_refit["passed"] is False
    assert any("refit_step" in issue for issue in over_refit["issues"])
    # Non-contiguous rolling-window pieces -> caught (covers embargo_days=0 path)
    gap_rec = {
        "fold_id": 0,
        "train_idx": [*list(range(0, 269)), 270],
        "embargo_idx": [],
        "val_idx": list(range(271, 301)),
        "test_idx": list(range(301, 322)),
        "test_checkpoint_year": 2023,
        "test_years": ["2024-01-02"],
    }
    gapped = audit_fold_isolation(
        [gap_rec], window_days=300, embargo_days=0, val_days=30, refit_step=21
    )
    assert gapped["passed"] is False
    assert any("not contiguous" in issue for issue in gapped["issues"])
    ok_rec = {
        "fold_id": 0,
        "train_idx": list(range(0, 270)),
        "embargo_idx": [],
        "val_idx": list(range(270, 300)),
        "test_idx": list(range(300, 321)),
        "test_checkpoint_year": 2023,
        "test_years": ["2024-01-02"],
    }
    assert (
        audit_fold_isolation([ok_rec], window_days=300, embargo_days=0, val_days=30, refit_step=21)[
            "passed"
        ]
        is True
    )
    # Mutate: overlapping train/val -> caught
    bad3 = json.loads(json.dumps(records))
    bad3[0]["train_idx"] = [i + 1000 for i in bad3[0]["train_idx"]]
    assert (
        audit_fold_isolation(bad3, window_days=300, embargo_days=10, val_days=30)["passed"] is False
    )


# ---------------------------------------------------------------------------
# Deterministic verdict logic (both dev and lockbox required)
# ---------------------------------------------------------------------------


def _ev(cond: dict[str, bool], ok: bool = True) -> dict[str, Any]:
    return {"ok": ok, "conditions": cond, "checks": {}, "n": 100}


def test_verdict_branch_matrix() -> None:
    net_true = {"net": True, "keep_anchor": False}
    none_true = {"net": False, "keep_anchor": True}
    assert compute_verdict(_ev(net_true), _ev(net_true))["verdict"] == "PROMOTE_NET"
    assert compute_verdict(_ev(net_true), _ev(none_true))["verdict"] == "KEEP_ANCHOR"
    assert compute_verdict(_ev(none_true), _ev(net_true))["verdict"] == "KEEP_ANCHOR"
    assert compute_verdict(_ev(none_true), _ev(none_true))["verdict"] == "KEEP_ANCHOR"
    # Missing/empty lockbox always forces conservative fallback even if dev looks great
    v_missing = compute_verdict(_ev(net_true), _ev(net_true, ok=False))
    assert v_missing["verdict"] == "KEEP_ANCHOR" and v_missing["both_splits_available"] is False
    # Conditions output captures both splits
    out = compute_verdict(_ev(net_true), _ev(net_true))
    assert out["dev_conditions"] == net_true and out["lockbox_conditions"] == net_true
    assert out["both_splits_required"] is True


# ---------------------------------------------------------------------------
# Full synthetic end-to-end + determinism + REFORMS artifacts
# ---------------------------------------------------------------------------


def _tiny_cfg() -> RunConfig:
    return RunConfig(
        window_days=150,
        refit_step=63,
        embargo_days=10,
        val_days=30,
        min_train_days=100,
        seeds=(11,),
        max_epochs=4,
        patience=2,
        max_headlines=6,
        text_encoder="hash",
        d_model=8,
        n_heads=2,
        n_plr_freqs=4,
        d_plr_embed=2,
        k_ensemble=4,
        dropout=0.0,
        synthetic_start="2023-06-01",
        synthetic_end="2025-06-30",
        synthetic_seed=11,
        max_articles_per_day_synthetic=6,
        dev_start="2024-01-01",
        dev_end="2024-12-31",
        lockbox_start="2025-01-01",
        lockbox_end="2025-06-30",
        mcs_reps=100,
        mcs_block_size=5,
        causal_pivots=2,
        verify_rocm_parity=False,
    )


def test_end_to_end_synthetic_pipeline_artifacts_and_determinism(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    summary1 = run_end_to_end(tmp_path, cfg, source="synthetic", prefer_cpu=True, do_ingest=True)
    assert summary1["verdict"] in {"PROMOTE_NET", "KEEP_ANCHOR"}
    assert summary1["causal_prefix_invariance_passed"] is True
    coverage = summary1["coverage"]
    assert coverage["n_eligible_sessions_with_news"] > 0
    assert coverage["inner_train_to_test_gap_sessions"] == (cfg.embargo_days + cfg.val_days)
    assert coverage["news_in_inner_train_feasible"] is True
    assert coverage["earliest_test_date_with_news_in_inner_train"] is not None
    assert summary1["dev"]["n"] > 100 and summary1["lockbox"]["n"] > 30
    assert summary1["training_audit"]["passed"] is True
    train_summary = summary1["training_audit"]["summary"]
    assert train_summary["n_seed_runs"] == sum(train_summary["fold_seed_counts"].values())
    assert train_summary["median_epochs_run"] >= 1.0
    assert np.isfinite(train_summary["max_step0_anchor_rel_diff"])
    assert train_summary["max_step0_anchor_rel_diff"] < 1e-4
    art = Path(summary1["artifact_dir"])
    required = [
        "oof_predictions.parquet",
        "reforms_manifest.json",
        "verdict.json",
        "diagnostics.json",
        "config.json",
        "training_diagnostics.json",
        "fold_records.json",
        "artifact_manifest.json",
    ]
    for name in required:
        assert (art / name).exists(), name
    oof = pl.read_parquet(art / "oof_predictions.parquet")
    assert oof.height == summary1["dev"]["n"] + summary1["lockbox"]["n"]
    for split in ("dev", "lockbox"):
        sub = oof.filter(pl.col("split") == split)
        assert sub.height > 0
        for m in MODEL_NAMES:
            vals = sub.get_column(f"pred_{m}").to_numpy().astype(float)
            assert np.all(np.isfinite(vals)) and np.all(vals > 0.0)
        assert (
            sub.get_column("date") if "date" in sub.columns else sub.get_column("session_date")
        ).is_sorted()
    dev = oof.filter(pl.col("split") == "dev")
    lock = oof.filter(pl.col("split") == "lockbox")
    assert str(dev.get_column("session_date").min()) >= cfg.dev_start
    assert str(dev.get_column("session_date").max()) <= cfg.dev_end
    assert str(lock.get_column("session_date").min()) >= cfg.lockbox_start
    assert str(lock.get_column("session_date").max()) <= cfg.lockbox_end
    # Lockbox checkpoint fixed at 2024 for both 2025 dates
    assert set(lock.get_column("ckpt_year").unique().to_list()) == {2024}
    for yr_key, grp in dev.partition_by("test_year", as_dict=True).items():
        y_int = int(yr_key[0])
        assert set(grp.get_column("ckpt_year").unique().to_list()) == {min(y_int - 1, 2024)}
    # REFORMS manifest has all 8 modules and valid deterministic hash
    manifest = json.loads((art / "reforms_manifest.json").read_text())
    assert set(manifest["modules"].keys()) == {
        "01_study_goals",
        "02_data",
        "03_code_computation",
        "04_preprocessing",
        "05_models",
        "06_evaluation",
        "07_leakage_validity",
        "08_results_verdict",
    }
    assert manifest["modules"]["07_leakage_validity"]["causal_prefix_invariance"]["passed"] is True
    bronze_hashes = manifest["modules"]["02_data"]["bronze_hashes"]
    assert "data/bronze/bars_vti_5m.parquet" in bronze_hashes
    assert "data/bronze/news.parquet" in bronze_hashes
    assert "data/bronze/cboe_vol.parquet" in bronze_hashes
    assert manifest["modules"]["07_leakage_validity"]["fold_isolation"]["passed"] is True
    payload = {k: v for k, v in manifest.items() if k not in ("run_id", "manifest_sha256", "note")}
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    assert manifest["manifest_sha256"] == digest
    assert manifest["run_id"] == digest[:12]
    assert manifest["config_sha256"] == cfg.config_hash
    code_meta = manifest["modules"]["03_code_computation"]["code"]
    assert code_meta["n_files"] > 0
    assert code_meta["source_tree_sha256"] != hashlib.sha256(b"").hexdigest()
    assert "packages/vol-eval/src/vol_eval/pipeline.py" in code_meta["files"]
    assert code_meta["uv_lock_sha256"] is not None
    # Diagnostics / training diagnostics / artifact manifest exist and parse
    diag = json.loads((art / "diagnostics.json").read_text())
    assert diag["fold_isolation"]["passed"] is True
    assert "training_audit" in diag and "post_model_audit" in diag
    assert "pre_model" in diag
    assert diag["pre_model"]["panel_qa"]["passed"] is True
    assert diag["pre_model"]["causal_prefix_invariance"]["passed"] is True
    assert diag["pre_model"]["entity_id"] == cfg.entity_id
    assert "data/bronze/bars_vti_5m.parquet" in diag["pre_model"]["bronze_hashes"]
    assert isinstance(summary1["pre_model_panel_warnings"], list)
    assert isinstance(summary1["post_model_issues_detail"], list)
    assert summary1["training_audit"]["summary"]["fold_seed_counts"]
    seed_diags = json.loads((art / "training_diagnostics.json").read_text())
    assert len(seed_diags) > 0
    assert all(d["nan_detected"] is False for d in seed_diags)
    fold_records = json.loads((art / "fold_records.json").read_text())
    assert len(fold_records) == manifest["modules"]["06_evaluation"]["fold_reports"]["total_folds"]
    art_manifest = json.loads((art / "artifact_manifest.json").read_text())
    assert art_manifest["run_id"] == manifest["run_id"]
    assert "artifact_manifest.json" not in art_manifest["files"]
    assert (tmp_path / "artifacts" / "latest.json").exists()
    first_artifact_files = dict(art_manifest["files"])
    # Repeat run: deterministic inputs + CPU + fixed seeds -> identical manifest hash & run id
    summary2 = run_end_to_end(tmp_path, cfg, source="synthetic", prefer_cpu=True, do_ingest=True)
    assert summary2["manifest_sha256"] == summary1["manifest_sha256"]
    assert summary2["run_id"] == summary1["run_id"]
    assert summary2["dev"]["qlike"] == summary1["dev"]["qlike"]
    assert summary2["lockbox"]["qlike"] == summary1["lockbox"]["qlike"]
    # Every deterministic artifact file hash must be identical across repeated runs
    # (no wall-clock timing is embedded in hashed artifacts).
    second_manifest = json.loads((art / "artifact_manifest.json").read_text())
    assert second_manifest["files"] == first_artifact_files


def test_prepare_rejects_data_anomalies_end_to_end(tmp_path: Path) -> None:
    """Injected data anomalies must be caught by prepare_from_bronze before any model fitting."""
    from vol_data.io import update_sha256_manifest, write_parquet_atomic
    from vol_data.quality import DataQualityError
    from vol_eval.pipeline import bronze_paths, prepare_from_bronze, write_synthetic_bronze

    cfg = _tiny_cfg()
    root = tmp_path / "anom"
    write_synthetic_bronze(root, cfg)
    b = bronze_paths(root)
    bars = pl.read_parquet(b["bars"])
    # Inject IEX-like low volume into bronze -> QA gate must block in prepare
    low = bars.with_columns((pl.col("volume") * 0.01).cast(pl.Int64).alias("volume"))
    h = write_parquet_atomic(low, b["bars"], sort_by=["entity_id", "ts_utc"])
    update_sha256_manifest(b["sha"], {"data/bronze/bars_vti_5m.parquet": h})
    with pytest.raises(DataQualityError, match=r"quality gate failed|IEX"):
        prepare_from_bronze(root, cfg, source="synthetic")
    # Restore bars, corrupt news with a future timestamp -> QA gate blocks
    h_bars_restored = write_parquet_atomic(bars, b["bars"], sort_by=["entity_id", "ts_utc"])
    news = pl.read_parquet(b["news"])
    future = news.slice(0, 1).with_columns(
        pl.lit("future-canary").alias("article_id"),
        pl.lit(dt.datetime(2099, 1, 1, 12, 0, tzinfo=dt.UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("created_at_utc"),
    )
    bad_news = pl.concat([news, future])
    h_news_bad = write_parquet_atomic(bad_news, b["news"], sort_by=["created_at_utc", "article_id"])
    update_sha256_manifest(
        b["sha"],
        {
            "data/bronze/bars_vti_5m.parquet": h_bars_restored,
            "data/bronze/news.parquet": h_news_bad,
        },
    )
    with pytest.raises(DataQualityError, match=r"quality gate failed|future"):
        prepare_from_bronze(
            root, cfg, source="synthetic", now_utc=dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
        )


# ---------------------------------------------------------------------------
# Configuration validation, net-absence conservatism, CLI and snapshot hygiene
# ---------------------------------------------------------------------------


def test_run_config_validate_rejects_inconsistent_configs() -> None:
    RunConfig().validate()
    bad_overlap = RunConfig(dev_end="2025-06-30", lockbox_start="2025-01-01")
    with pytest.raises(ValueError, match=r"straddle|strictly|Lockbox"):
        bad_overlap.validate()
    with pytest.raises(ValueError, match="Invalid rolling geometry"):
        RunConfig(window_days=100, embargo_days=22, val_days=200).validate()
    with pytest.raises(ValueError, match="unique"):
        RunConfig(seeds=(11, 11)).validate()
    with pytest.raises(ValueError, match="non-empty"):
        RunConfig(seeds=()).validate()
    with pytest.raises(ValueError, match="d_model"):
        RunConfig(d_model=0).validate()
    with pytest.raises(ValueError, match="divisible"):
        RunConfig(d_model=10, n_heads=4).validate()
    with pytest.raises(ValueError, match="winsor"):
        RunConfig(winsor_q=(0.9, 0.1)).validate()
    with pytest.raises(ValueError, match=r"dev_start|dev_end"):
        RunConfig(dev_start="2024-12-31", dev_end="2024-01-01").validate()
    with pytest.raises(ValueError, match="data_start"):
        RunConfig(data_start="2024-01-01", dev_start="2023-10-01").validate()
    with pytest.raises(ValueError, match="text_encoder"):
        RunConfig(text_encoder="bogus").validate()
    with pytest.raises(ValueError, match=r"geometry|Invalid rolling"):
        RunConfig(min_train_days=900, window_days=1000, embargo_days=22, val_days=200).validate()
    with pytest.raises(ValueError, match=r"Unknown RunConfig keys"):
        RunConfig.from_dict({"not_a_config_field": 1})
    with pytest.raises(ValueError, match="entity_id"):
        RunConfig(entity_id="  ").validate()
    with pytest.raises(ValueError, match="entity_id"):
        RunConfig(entity_id="../escape").validate()
    with pytest.raises(ValueError, match="finite"):
        RunConfig(glm_l2=float("nan")).validate()
    with pytest.raises(ValueError, match="finite"):
        RunConfig(min_median_daily_volume=float("inf")).validate()
    with pytest.raises(ValueError, match="calm_degradation_max"):
        RunConfig(calm_degradation_max=float("nan")).validate()
    with pytest.raises(ValueError, match="max_headlines"):
        RunConfig(max_headlines=65).validate()
    with pytest.raises(ValueError, match="max_headlines"):
        RunConfig(max_headlines=0).validate()
    with pytest.raises(ValueError, match="max_articles_per_day"):
        RunConfig(max_articles_per_day_synthetic=1).validate()
    with pytest.raises(ValueError, match="max_epochs"):
        RunConfig(max_epochs=0).validate()
    with pytest.raises(ValueError, match="dropout"):
        RunConfig(dropout=1.0).validate()
    with pytest.raises(ValueError, match="encoder_max_length"):
        RunConfig(encoder_max_length=0).validate()
    with pytest.raises(ValueError, match="min_median_daily_volume"):
        RunConfig(min_median_daily_volume=0.0).validate()
    with pytest.raises(ValueError, match="winsor_q"):
        RunConfig.from_dict({"winsor_q": [0.5]}).validate()
    with pytest.raises(ValueError, match="integers"):
        RunConfig.from_dict({"seeds": ["11"]}).validate()


def test_cli_invalid_config_returns_clean_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from vol_eval.cli import main as cli_main

    rc = cli_main(
        ["--root", str(tmp_path), "ingest", "--source", "synthetic", "--window-days", "100"]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "geometry" in captured.err.lower() or "window" in captured.err.lower()


def test_split_conditions_requires_valid_mcs_included_list() -> None:
    from vol_eval.evaluation import split_conditions

    cfg = RunConfig()
    frame = pl.DataFrame({"has_news": [1.0, 1.0]})
    slices: dict[str, Any] = {"models": {}}
    dm: dict[str, dict[str, Any]] = {}
    valid_mcs: dict[str, Any] = {
        "ok": True,
        "included": ["net"],
        "excluded": ["anchor"],
    }
    checks, conditions, _, _ = split_conditions(
        frame, cfg=cfg, mcs_dict=valid_mcs, dm=dm, slices=slices
    )
    assert checks["mcs_ok"] is True and checks["anchor_excluded_mcs"] is True
    assert checks["net_in_mcs"] is True and conditions["keep_anchor"] is True
    malformed_cases = (
        {"ok": True},
        {"ok": True, "included": None},
        {"ok": True, "included": ["net", 2]},
        {"ok": True, "included": ["net", "net"]},
        {"ok": False, "included": ["net"]},
    )
    for bad in malformed_cases:
        checks_bad, cond_bad, _, _ = split_conditions(
            frame, cfg=cfg, mcs_dict=bad, dm=dm, slices=slices
        )
        assert checks_bad["mcs_ok"] is False, bad
        assert checks_bad["anchor_excluded_mcs"] is False, bad
        assert checks_bad["net_in_mcs"] is False, bad
        assert cond_bad == {"net": False, "keep_anchor": True}, bad


def test_split_conditions_guards_malformed_mcs_partition_dm_and_slices() -> None:
    from vol_eval.evaluation import split_conditions
    from vol_eval.promotion import sig_beats

    cfg = RunConfig()
    frame = pl.DataFrame({"has_news": [1.0, 1.0]})
    slices: dict[str, Any] = {"models": {}}
    dm: dict[str, dict[str, Any]] = {}
    malformed_partitions = (
        {"ok": True, "included": ["net", "X"], "excluded": ["anchor"]},
        {"ok": True, "included": ["net"], "excluded": ["net"]},
        {"ok": True, "included": ["net"], "excluded": []},
        {"ok": True, "included": ["net"], "excluded": "anchor"},
    )
    for bad in malformed_partitions:
        checks, conditions, _, _ = split_conditions(
            frame,
            cfg=cfg,
            mcs_dict=bad,
            dm=dm,
            slices=slices,
        )
        assert checks["mcs_ok"] is False, bad
        assert conditions["keep_anchor"] is True, bad
    checks, conditions, _, ratio = split_conditions(
        frame,
        cfg=cfg,
        mcs_dict={"ok": True, "included": ["net"], "excluded": ["anchor"]},
        dm=cast("Any", {"net_vs_anchor": "not-a-mapping"}),
        slices=cast("Any", {"models": {"anchor": None, "net": {"calm_qlike": "bad"}}}),
    )
    assert checks["net_beats_anchor"] is False
    assert checks["net_calm_guardrail"] is False
    assert math.isnan(ratio)
    assert conditions["keep_anchor"] is True

    # sig_beats rejects non-finite/out-of-range p-values and non-mapping payloads.
    assert sig_beats({"ok": True, "mean_loss_diff": -1.0, "p_value": -0.1}, 0.05) is False
    assert sig_beats({"ok": True, "mean_loss_diff": -1.0, "p_value": 1.1}, 0.05) is False
    assert sig_beats({"ok": True, "mean_loss_diff": -1.0, "p_value": float("nan")}, 0.05) is False
    assert sig_beats({"ok": True, "mean_loss_diff": "-1", "p_value": 0.01}, 0.05) is False
    assert sig_beats(cast("Any", None), 0.05) is False
    assert sig_beats({"ok": True, "mean_loss_diff": -1.0, "p_value": 0.01}, 0.05) is True


def test_cli_live_ingest_missing_credentials_exit_code_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from vol_eval.cli import main as cli_main

    for key in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)
    rc = cli_main(["--root", str(tmp_path), "ingest", "--source", "live"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "credentials" in captured.err.lower()


def test_synthetic_bronze_snapshot_replaces_stale_manifest(tmp_path: Path) -> None:
    from vol_data.io import write_json_atomic, write_sha256_manifest_exact
    from vol_eval.pipeline import bronze_paths, write_synthetic_bronze

    root = tmp_path / "root"
    cfg = RunConfig(synthetic_start="2024-01-02", synthetic_end="2024-01-31")
    b = bronze_paths(root)
    b["sha"].parent.mkdir(parents=True, exist_ok=True)
    write_sha256_manifest_exact(
        b["sha"],
        {"data/bronze/stale_old_file.parquet": "deadbeef", "stale/key.txt": "deadbeef"},
    )
    write_json_atomic(b["source"], {"source": "stale"})
    meta = write_synthetic_bronze(root, cfg)
    assert meta["source"] == "synthetic"
    sha = json.loads(b["sha"].read_text())
    assert "data/bronze/stale_old_file.parquet" not in sha and "stale/key.txt" not in sha
    assert set(sha.keys()) == {
        "data/bronze/bars_vti_5m.parquet",
        "data/bronze/news.parquet",
        "data/bronze/cboe_vol.parquet",
    }


def test_ingest_live_bronze_orchestration_with_mocked_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise live ingestion through injected last-mile adapters + generic sink."""
    import vol_eval.pipeline as pipeline_mod
    import vol_eval.sources as sources_mod
    from vol_core.result import Ok
    from vol_data.adapters import AlpacaCredentials
    from vol_data.calendar import session_frame
    from vol_data.quality import audit_bars, audit_cboe, audit_news
    from vol_data.synthetic import generate_synthetic_dataset
    from vol_features.panel_builder import build_volatility_panel

    ds = generate_synthetic_dataset("2024-01-02", "2024-03-28", seed=7)
    now = dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
    sessions = ds.sessions
    bars_clean, _, _ = audit_bars(ds.bars, sessions, now_utc=now)
    news_clean, _ = audit_news(ds.news, sessions, now_utc=now)
    cboe_clean, _ = audit_cboe(ds.cboe, sessions)
    panel = build_volatility_panel(
        bars_clean,
        news_clean,
        cboe_clean,
        session_frame(sessions),
    )
    assert panel.height == len(sessions)

    def _csv(col_name: str, values: list[float]) -> bytes:
        lines = ["DATE,OPEN,HIGH,LOW,CLOSE" if col_name == "CLOSE" else f"DATE,{col_name}"]
        for d, v in zip(ds.cboe.get_column("session_date").to_list(), values, strict=True):
            ds_str = d.strftime("%m/%d/%Y")
            if col_name == "CLOSE":
                lines.append(f"{ds_str},{v},{v},{v},{v}")
            else:
                lines.append(f"{ds_str},{v}")
        return ("\n".join(lines) + "\n").encode("utf-8")

    raw_cboe = {
        "VIX": _csv("CLOSE", ds.cboe.get_column("vix_close").to_list()),
        "VIX3M": _csv("CLOSE", ds.cboe.get_column("vix3m_close").to_list()),
        "VVIX": _csv("VVIX", ds.cboe.get_column("vvix_close").to_list()),
        "SKEW": _csv("SKEW", ds.cboe.get_column("skew_close").to_list()),
    }

    class FakeBars:
        def __init__(self, credentials: AlpacaCredentials) -> None:
            assert credentials.api_key == "test-key"

        def fetch_bars(self, start: dt.datetime, end: dt.datetime, symbol: str = "VTI") -> Any:
            return Ok(
                bars_clean.select(
                    [
                        "entity_id",
                        "ts_utc",
                        "session_date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                    ]
                )
            )

    class FakeNews:
        def __init__(self, credentials: AlpacaCredentials) -> None:
            pass

        def fetch_news(self, start: dt.datetime, end: dt.datetime) -> Any:
            return Ok(news_clean)

        def earliest_available(self, start: dt.datetime, end: dt.datetime) -> Any:
            return Ok(news_clean.get_column("created_at_utc").min() if news_clean.height else None)

    class FakeCboe:
        def fetch_raw(self) -> Any:
            return Ok(raw_cboe)

    def _fake_from_env(_env: dict[str, str] | None = None) -> Any:
        return Ok(AlpacaCredentials("test-key", "test-secret"))

    monkeypatch.setattr(
        sources_mod.AlpacaCredentials,
        "from_env",
        staticmethod(_fake_from_env),
    )
    monkeypatch.setattr(sources_mod, "AlpacaBarsAdapter", FakeBars)
    monkeypatch.setattr(sources_mod, "AlpacaNewsAdapter", FakeNews)
    monkeypatch.setattr(sources_mod, "CboeAdapter", FakeCboe)
    cfg = RunConfig(live_start="2024-01-02", live_end="2024-03-28")
    root = tmp_path / "live"
    meta = pipeline_mod.ingest_live_bronze(root, cfg)
    assert meta["source"] == "live"
    assert meta["news_history_gap"] is True
    assert meta["news_effective_start_utc"] is not None
    assert "test-secret" not in json.dumps(meta)
    b = pipeline_mod.bronze_paths(root)
    sha = json.loads(b["sha"].read_text())
    assert "data/bronze/cboe/VIX_History.csv" in sha
    assert len([k for k in sha if k.startswith("data/bronze/cboe/")]) == 4
    prepared = pipeline_mod.prepare_from_bronze(root, cfg, source="live", now_utc=now)
    assert prepared.panel_qa["passed"] is True
    assert prepared.causal_report["passed"] is True


def test_prepare_rejects_future_bar_timestamp(tmp_path: Path) -> None:
    from vol_data.io import update_sha256_manifest, write_parquet_atomic
    from vol_data.quality import DataQualityError
    from vol_eval.pipeline import bronze_paths, prepare_from_bronze, write_synthetic_bronze

    cfg = RunConfig(
        synthetic_start="2024-01-02",
        synthetic_end="2024-01-31",
        dev_start="2024-01-02",
        dev_end="2024-01-31",
        lockbox_start="2024-02-01",
        lockbox_end="2024-02-29",
        window_days=30,
        embargo_days=3,
        val_days=5,
        min_train_days=10,
        refit_step=5,
        seeds=(11,),
        max_headlines=2,
        text_encoder="hash",
        mcs_reps=20,
        mcs_block_size=2,
        causal_pivots=1,
        verify_rocm_parity=False,
    )
    root = tmp_path / "futurebar"
    write_synthetic_bronze(root, cfg)
    b = bronze_paths(root)
    bars = pl.read_parquet(b["bars"])
    future_ts = dt.datetime(2024, 2, 1, 14, 30, tzinfo=dt.UTC)
    future_row = bars.slice(0, 1).with_columns(
        pl.lit(future_ts).cast(pl.Datetime("ns", "UTC")).alias("ts_utc"),
        pl.lit(dt.date(2024, 2, 1)).alias("session_date"),
    )
    h_future = write_parquet_atomic(
        pl.concat([bars, future_row]), b["bars"], sort_by=["entity_id", "ts_utc"]
    )
    update_sha256_manifest(b["sha"], {"data/bronze/bars_vti_5m.parquet": h_future})
    with pytest.raises(DataQualityError, match=r"quality gate failed|future"):
        prepare_from_bronze(
            root,
            cfg,
            source="synthetic",
            now_utc=dt.datetime(2024, 1, 31, 23, 0, tzinfo=dt.UTC),
        )


def test_prepare_rejects_bronze_manifest_tamper(tmp_path: Path) -> None:
    from vol_data.io import write_parquet_atomic
    from vol_eval.pipeline import (
        PipelineError,
        bronze_paths,
        prepare_from_bronze,
        write_synthetic_bronze,
    )

    cfg = _tiny_cfg()
    root = tmp_path / "tamper"
    write_synthetic_bronze(root, cfg)
    b = bronze_paths(root)
    bars = pl.read_parquet(b["bars"])
    # Modify bronze bytes WITHOUT updating the SHA-256 manifest -> must fail before QA.
    write_parquet_atomic(bars.head(5), b["bars"], sort_by=["entity_id", "ts_utc"])
    with pytest.raises(PipelineError, match="SHA-256 manifest"):
        prepare_from_bronze(root, cfg, source="synthetic")


def test_evaluate_oof_split_rejects_duplicate_dates() -> None:
    df = pl.DataFrame(
        {
            "session_date": [dt.date(2024, 1, 2), dt.date(2024, 1, 2)],
            "y_rv": [1e-4, 1e-4],
            "pred_anchor": [1e-4, 1e-4],
            "pred_net": [1e-4, 1e-4],
            "vix_lag1": [15.0, 15.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate session_date"):
        evaluate_oof_split(df, RunConfig(mcs_reps=10))


def test_end_to_end_post_model_audit_failure_blocks_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vol_eval.artifacts as artifacts_mod
    from vol_eval.pipeline import PipelineError

    def failing_audit(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "passed": False,
            "issues": [
                {
                    "code": "injected_post_model_error",
                    "severity": "error",
                    "count": 1,
                    "detail": "injected failure for gate test",
                    "examples": [],
                }
            ],
            "n_issues": 1,
            "n_errors": 1,
            "n_warnings": 0,
        }

    monkeypatch.setattr(artifacts_mod, "audit_oof_post_model", failing_audit)
    cfg = _tiny_cfg()
    with pytest.raises(PipelineError, match="Post-model anomaly audit failed"):
        run_end_to_end(tmp_path, cfg, source="synthetic", prefer_cpu=True, do_ingest=True)


def test_load_prepared_for_train_rejects_panel_or_report_tamper(tmp_path: Path) -> None:
    import hashlib

    from vol_data.lake import gold_paths
    from vol_eval.pipeline import (
        PipelineError,
        load_prepared_for_train,
        prepare_from_bronze,
        write_synthetic_bronze,
    )

    cfg = _tiny_cfg()
    root = tmp_path / "prep-verify"
    write_synthetic_bronze(root, cfg)
    prepared = prepare_from_bronze(root, cfg, source="synthetic")
    panel_path = gold_paths(root, cfg.entity_id)["panel"]
    report_path = gold_paths(root, cfg.entity_id)["pre_model_report"]
    original_panel = panel_path.read_bytes()
    loaded, _meta = load_prepared_for_train(root, cfg)
    assert loaded.panel.height == prepared.panel.height

    # Tampered panel bytes -> hash mismatch before training
    panel_path.write_bytes(original_panel + b"tamper")
    with pytest.raises(PipelineError, match="hash does not match"):
        load_prepared_for_train(root, cfg)
    panel_path.write_bytes(original_panel)

    # Report missing the panel hash -> refuse rather than silently skipping check
    report = json.loads(report_path.read_text())
    report["quality_reports"]["silver_hashes"].pop("gold_panel")
    report_path.write_text(json.dumps(report))
    with pytest.raises(PipelineError, match=r"missing quality_reports\.silver_hashes\.gold_panel"):
        load_prepared_for_train(root, cfg)

    # Report missing panel config -> refuse
    report = json.loads(json.dumps(report))
    report["quality_reports"]["silver_hashes"]["gold_panel"] = hashlib.sha256(
        original_panel
    ).hexdigest()
    report.pop("panel_config")
    report_path.write_text(json.dumps(report))
    with pytest.raises(PipelineError, match=r"missing panel_config\.max_headlines"):
        load_prepared_for_train(root, cfg)

    # Report whose pre-model audits did not pass -> refuse to train
    report = json.loads(json.dumps(report))
    report["panel_config"] = {"entity_id": cfg.entity_id, "max_headlines": cfg.max_headlines}
    report["panel_qa"]["passed"] = False
    report_path.write_text(json.dumps(report))
    with pytest.raises(PipelineError, match=r"panel_qa is missing or did not pass"):
        load_prepared_for_train(root, cfg)

    report["panel_qa"]["passed"] = True
    report["causal_prefix_invariance"]["passed"] = False
    report_path.write_text(json.dumps(report))
    with pytest.raises(PipelineError, match=r"causal_prefix_invariance is missing or did not pass"):
        load_prepared_for_train(root, cfg)

    report["causal_prefix_invariance"]["passed"] = True
    report.pop("bronze_hashes")
    report_path.write_text(json.dumps(report))
    with pytest.raises(PipelineError, match=r"missing bronze_hashes"):
        load_prepared_for_train(root, cfg)

    report["bronze_hashes"] = {}
    report_path.write_text(json.dumps(report))
    with pytest.raises(PipelineError, match=r"bronze_hashes missing verified entries"):
        load_prepared_for_train(root, cfg)

    report["bronze_hashes"] = prepared.pre_model_report["bronze_hashes"]
    report["entity_id"] = "QQQ"
    report_path.write_text(json.dumps(report))
    with pytest.raises(PipelineError, match=r"entity_id"):
        load_prepared_for_train(root, cfg)


def test_prepare_rejects_bronze_structural_dtype_anomalies(tmp_path: Path) -> None:
    from vol_data.io import update_sha256_manifest, write_parquet_atomic
    from vol_eval.pipeline import (
        PipelineError,
        bronze_paths,
        prepare_from_bronze,
        write_synthetic_bronze,
    )

    cfg = _tiny_cfg()
    root = tmp_path / "bad-dtype"
    write_synthetic_bronze(root, cfg)
    b = bronze_paths(root)
    bars = pl.read_parquet(b["bars"])
    naive_bars = bars.with_columns(pl.col("ts_utc").dt.replace_time_zone(None).alias("ts_utc"))
    h = write_parquet_atomic(naive_bars, b["bars"], sort_by=["entity_id", "ts_utc"])
    update_sha256_manifest(b["sha"], {"data/bronze/bars_vti_5m.parquet": h})
    with pytest.raises(PipelineError, match=r"ts_utc must be Datetime"):
        prepare_from_bronze(root, cfg, source="synthetic")

    # Restore bars; corrupt CBOE session_date dtype -> controlled PipelineError
    h2 = write_parquet_atomic(bars, b["bars"], sort_by=["entity_id", "ts_utc"])
    cboe = pl.read_parquet(b["volatility"])
    bad_cboe = cboe.with_columns(pl.col("session_date").cast(pl.String).alias("session_date"))
    h3 = write_parquet_atomic(bad_cboe, b["volatility"], sort_by=["session_date"])
    update_sha256_manifest(
        b["sha"],
        {
            "data/bronze/bars_vti_5m.parquet": h2,
            "data/bronze/cboe_vol.parquet": h3,
        },
    )
    with pytest.raises(PipelineError, match=r"session_date must be Date"):
        prepare_from_bronze(root, cfg, source="synthetic")


def test_entity_generic_prepare_uses_entity_paths_and_metadata(tmp_path: Path) -> None:
    from vol_data.lake import gold_paths, silver_paths
    from vol_eval.pipeline import prepare_from_bronze, write_synthetic_bronze

    cfg = RunConfig(
        entity_id="QQQ",
        window_days=150,
        refit_step=63,
        embargo_days=10,
        val_days=30,
        min_train_days=100,
        synthetic_start="2024-01-02",
        synthetic_end="2024-03-28",
        synthetic_seed=7,
        max_articles_per_day_synthetic=4,
        max_headlines=6,
        causal_pivots=1,
        dev_start="2024-01-02",
        dev_end="2024-03-28",
        lockbox_start="2024-04-01",
        lockbox_end="2024-06-28",
        verify_rocm_parity=False,
    )
    root = tmp_path / "qqq"
    meta = write_synthetic_bronze(root, cfg)
    assert meta["entity_id"] == "QQQ"
    prepared = prepare_from_bronze(root, cfg, source="synthetic")
    assert prepared.panel_qa["passed"] is True
    assert prepared.pre_model_report["entity_id"] == "QQQ"
    assert prepared.pre_model_report["panel_config"]["entity_id"] == "QQQ"
    assert gold_paths(root, "QQQ")["panel"].name == "panel_qqq.parquet"
    assert gold_paths(root, "QQQ")["panel"].exists()
    assert silver_paths(root, "QQQ")["bars"].name == "bars_qqq_5m.parquet"
    assert set(prepared.panel.get_column("session_date").to_list())


def test_run_config_rejects_malformed_scalar_types_and_bools() -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"window_days": "1000"}, "window_days"),
        ({"d_model": "150"}, "d_model"),
        ({"mcs_reps": "10"}, "mcs_reps"),
        ({"window_days": True}, "window_days"),
        ({"d_model": True}, "d_model"),
        ({"mcs_reps": True}, "mcs_reps"),
        ({"max_headlines": True}, "max_headlines"),
        ({"n_heads": 0}, "n_heads"),
        ({"dm_horizon": True}, "dm_horizon"),
        ({"causal_pivots": True}, "causal_pivots"),
        ({"verify_rocm_parity": 1}, "verify_rocm_parity"),
        ({"seeds": (True, 22)}, "seeds"),
        ({"seeds": "11"}, "seeds"),
        ({"winsor_q": (False, 0.99)}, "winsor_q"),
        ({"glm_l2": "0.1"}, "glm_l2"),
        ({"glm_l2": float("nan")}, "finite"),
        ({"dm_alpha": float("inf")}, "finite"),
        ({"dropout": float("nan")}, "finite"),
    ]
    for kwargs, pattern in cases:
        with pytest.raises(ValueError, match=pattern):
            RunConfig(**kwargs).validate()


def test_fold_isolation_audit_handles_malformed_fold_records() -> None:
    cases: list[list[Any]] = [
        [{"fold_id": 0}],
        [
            {
                "fold_id": 0,
                "train_idx": "bad",
                "embargo_idx": [],
                "val_idx": [1],
                "test_idx": [2],
            }
        ],
        [
            {
                "fold_id": 0,
                "train_idx": [0],
                "embargo_idx": [],
                "val_idx": [1],
                "test_idx": [2],
                "test_checkpoint_year": 2023,
                "test_years": "2024-01-02",
            }
        ],
        [
            {
                "fold_id": 0,
                "train_idx": [0],
                "embargo_idx": [],
                "val_idx": [1],
                "test_idx": [2],
                "test_checkpoint_year": 2023,
                "test_years": ["not-a-date"],
            }
        ],
        ["not-an-object"],
    ]
    for folds in cases:
        rep = audit_fold_isolation(folds, window_days=2, embargo_days=0, val_days=1)
        assert rep["passed"] is False
        assert rep["issues"]


def test_load_prepared_for_train_rejects_stale_bronze_provenance(tmp_path: Path) -> None:
    from vol_data.io import update_sha256_manifest, write_parquet_atomic
    from vol_eval.pipeline import (
        PipelineError,
        bronze_paths,
        load_prepared_for_train,
        prepare_from_bronze,
        write_synthetic_bronze,
    )

    cfg = _tiny_cfg()
    root = tmp_path / "stale-bronze"
    write_synthetic_bronze(root, cfg)
    prepare_from_bronze(root, cfg, source="synthetic")
    b = bronze_paths(root)
    bars = pl.read_parquet(b["bars"])
    new_hash = write_parquet_atomic(
        bars.head(max(1, bars.height - 1)), b["bars"], sort_by=["entity_id", "ts_utc"]
    )
    update_sha256_manifest(b["sha"], {"data/bronze/bars_vti_5m.parquet": new_hash})
    with pytest.raises(PipelineError, match="stale relative to current bronze"):
        load_prepared_for_train(root, cfg)


def test_coverage_diagnostic_reports_news_inner_train_infeasibility() -> None:
    from vol_eval.preparation import coverage_diagnostic

    dates = [s.session_date for s in session_schedule("2020-01-01", "2023-12-31")]
    assert len(dates) > 1000
    news_start_idx = len(dates) - 10
    panel = pl.DataFrame(
        {
            "session_date": dates,
            "model_eligible": [True] * len(dates),
            "has_news": [int(i >= news_start_idx) for i in range(len(dates))],
        }
    )
    silver_news = pl.DataFrame(
        {
            "created_at_utc": [
                dt.datetime(2026, 4, 29, 2, 31, tzinfo=dt.UTC),
            ]
        }
    )
    cfg = RunConfig(
        window_days=1000,
        embargo_days=22,
        val_days=200,
        dev_start="2022-01-01",
        dev_end="2022-12-31",
    )
    cov = coverage_diagnostic(panel, silver_news, cfg)
    assert cov["n_eligible_sessions_with_news"] == 10
    assert cov["first_eligible_news_session_date"] == str(dates[news_start_idx])
    assert cov["inner_train_to_test_gap_sessions"] == 222
    # Inner train ends embargo+val+1 sessions before the test start, so the first
    # news session would enter inner training only at test index first_news+223.
    assert cov["earliest_test_date_with_news_in_inner_train"] is None
    assert cov["news_in_inner_train_feasible"] is False
    assert "beyond current eligible data" in str(cov["note"])


def test_analysis_scope_excludes_pre_data_start_and_surfaces_quality_gap() -> None:
    from vol_eval.folds import analysis_eligible_panel
    from vol_eval.preparation import coverage_diagnostic

    dates = [s.session_date for s in session_schedule("2019-01-01", "2024-12-31")]
    cutoff = dt.date(2021, 1, 1)
    panel = pl.DataFrame(
        {
            "session_date": dates,
            "model_eligible": [i % 7 != 0 for i in range(len(dates))],
            "has_news": [1.0 if d >= cutoff else 0.0 for d in dates],
        }
    )
    cfg = RunConfig(
        data_start="2021-01-01",
        window_days=60,
        embargo_days=5,
        val_days=10,
        min_train_days=20,
        refit_step=10,
        dev_start="2023-01-01",
        dev_end="2023-12-31",
        lockbox_start="2024-01-01",
        lockbox_end="2024-06-30",
    )
    cfg.validate()
    scoped = analysis_eligible_panel(panel, data_start=cfg.data_start)
    assert scoped.height > 0
    assert scoped.filter(pl.col("session_date") < cutoff).height == 0
    assert scoped.get_column("session_date").is_sorted()
    assert scoped.get_column("model_eligible").all()
    expected = panel.filter(pl.col("model_eligible") & (pl.col("session_date") >= cutoff))
    assert scoped.height == expected.height
    silver_news = pl.DataFrame({"created_at_utc": [dt.datetime(2026, 4, 29, 2, 31, tzinfo=dt.UTC)]})
    cov = coverage_diagnostic(panel, silver_news, cfg)
    assert cov["data_start"] == "2021-01-01"
    assert cov["n_eligible_rows"] == int(panel["model_eligible"].sum())
    assert cov["analysis_eligible_rows"] == scoped.height
    assert (
        cov["n_eligible_rows_excluded_pre_scope"]
        == int(panel["model_eligible"].sum()) - scoped.height
    )
    assert cov["pre_scope_zero_news_fraction"] == 1.0
    assert cov["analysis_zero_news_fraction"] == 0.0
    assert "Excluded" in cov["note"] and "zero-news" in cov["note"]
