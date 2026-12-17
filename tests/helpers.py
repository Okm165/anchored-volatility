"""Shared synthetic/test helpers (explicitly synthetic; never market evidence)."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl
import torch
from vol_data.calendar import SessionInfo, session_frame
from vol_data.quality import audit_bars, audit_cboe, audit_news
from vol_data.synthetic import SyntheticDataset, generate_synthetic_dataset
from vol_features.panel_builder import build_volatility_panel


def clean_synthetic(
    start: str = "2024-01-01",
    end: str = "2024-06-28",
    *,
    seed: int = 7,
    max_articles_per_day: int = 10,
    now_utc: dt.datetime | None = None,
) -> tuple[
    SyntheticDataset, pl.DataFrame, pl.DataFrame, pl.DataFrame, list[SessionInfo], pl.DataFrame
]:
    ds = generate_synthetic_dataset(
        start, end, seed=seed, max_articles_per_day=max_articles_per_day
    )
    bars, rep_b, _ = audit_bars(ds.bars, ds.sessions)
    now = now_utc or dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
    news, rep_n = audit_news(ds.news, ds.sessions, now_utc=now)
    cboe, rep_c = audit_cboe(ds.cboe, ds.sessions)
    for rep in (rep_b, rep_n, rep_c):
        rep.assert_ok()
    sf = session_frame(ds.sessions)
    return ds, bars, news, cboe, ds.sessions, sf


def synthetic_panel(
    start: str = "2024-01-01",
    end: str = "2024-06-28",
    *,
    seed: int = 7,
    max_articles_per_day: int = 10,
) -> tuple[pl.DataFrame, list[SessionInfo], pl.DataFrame]:
    _ds, bars, news, cboe, sessions, sf = clean_synthetic(
        start, end, seed=seed, max_articles_per_day=max_articles_per_day
    )
    panel = build_volatility_panel(bars, news, cboe, sf)
    return panel, sessions, sf


def cross_attention_diag(
    *, fold_id: int = 1, seed: int = 11, **overrides: object
) -> dict[str, object]:
    """Build a valid final-model training diagnostics row with optional overrides."""
    base: dict[str, object] = {
        "fold_id": fold_id,
        "seed": seed,
        "epochs_run": 4,
        "best_epoch": 2,
        "initial_val_qlike": 0.20,
        "best_val_qlike": 0.19,
        "final_train_qlike": 0.18,
        "step0_anchor_max_rel_diff": 3.0e-15,
        "step0_gate_grad": -1.0e-4,
        "step1_gate": 1.0e-3,
        "final_gate": 0.02,
        "final_gate_tanh": 0.019997,
        "member_log_eta_std": 0.01,
        "member_delta_eta_std": 0.5,
        "step0_loss": 0.20,
        "max_grad_norm": 0.5,
        "nan_detected": False,
        "val_history": [0.20, 0.199, 0.192, 0.191, 0.193],
    }
    base.update(overrides)
    return base


def seed_torch(seed: int) -> None:
    """Seed torch's global RNG (typed wrapper over an incompletely stubbed API)."""
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
