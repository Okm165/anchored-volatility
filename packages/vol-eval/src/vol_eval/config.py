"""Experiment configuration with strict runtime validation and deterministic serialization."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from vol_core.validation import (
    is_strict_int,
    require_bool,
    require_float,
    require_int,
    require_quantile_pair,
    require_str,
)
from vol_core.values import canonical_json
from vol_data.contracts import validate_entity_id

ModelId = Literal["anchor", "net"]
Verdict = Literal["PROMOTE_NET", "KEEP_ANCHOR"]

MODEL_NAMES: Final[tuple[ModelId, ...]] = ("anchor", "net")
DM_PAIRS: Final[tuple[tuple[ModelId, ModelId], ...]] = (("net", "anchor"),)


class PipelineError(RuntimeError):
    """Domain pipeline failure with a user-actionable message."""


class CredentialsError(PipelineError):
    """Live data credentials are missing or invalid."""


@dataclass(frozen=True)
class RunConfig:
    # Instrument identity (single-asset default; all ingestion/layout layers are entity-generic)
    entity_id: str = "VTI"
    # Rolling walk-forward design (recent full-coverage era; W=700 keeps 2022 stress
    # inside every training window while preserving an untouched 2025-2026 lockbox)
    window_days: int = 700
    refit_step: int = 21
    embargo_days: int = 22
    val_days: int = 200
    min_train_days: int = 252
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)
    max_epochs: int = 80
    patience: int = 15
    max_headlines: int = 64
    text_encoder: str = "chrono"
    encoder_max_length: int = 128
    encoder_batch_size: int = 128
    verify_rocm_parity: bool = True
    # AnchoredNewsVolatilityNet hyperparameters — exact
    # final model contract values.
    d_model: int = 64
    n_heads: int = 4
    n_plr_freqs: int = 16
    d_plr_embed: int = 8
    k_ensemble: int = 16
    dropout: float = 0.2
    lr_neural: float = 1e-3
    lr_anchor: float = 1e-4
    weight_decay: float = 5e-2
    anchor_weight_decay: float = 1e-2
    grad_clip: float = 1.0
    # Shared convex-GLM L2 penalty. The cross-attention inner anchor uses the
    # docs exact value 1e-2; lockbox is never used for selection.
    glm_l2: float = 1e-2
    eta_half_width: float = 8.0
    winsor_q: tuple[float, float] = (0.005, 0.995)
    # Modeling scope: pre-2021 news is structurally incomplete (21% or fewer sessions
    # have any article); 2021 onward has complete news coverage on every session.
    data_start: str = "2021-01-01"
    # Evaluation periods (full fixed-window walk-forward)
    dev_start: str = "2023-10-01"
    dev_end: str = "2024-12-31"
    lockbox_start: str = "2025-01-01"
    lockbox_end: str = "2026-12-31"
    # Data source ranges: recent full-coverage Alpaca API era only (2021-01-01
    # onward; pre-2021 warmup rows were deleted).
    synthetic_start: str = "2013-12-01"
    synthetic_end: str = "2026-12-14"
    synthetic_seed: int = 20261215
    live_start: str = "2021-01-01"
    live_end: str = "2026-12-31"
    min_median_daily_volume: float = 1_000_000.0
    max_articles_per_day_synthetic: int = 10
    # Statistical gates
    dm_horizon: int = 1
    dm_alpha: float = 0.05
    mcs_size: float = 0.10
    mcs_reps: int = 5000
    mcs_block_size: int = 10
    mcs_method: Literal["max", "r"] = "max"
    mcs_bootstrap: Literal["cbb"] = "cbb"
    mcs_seed: int = 42
    calm_degradation_max: float = 0.01
    # Causality gate
    causal_pivots: int = 3
    causal_seed: int = 123

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(cast("tuple[object, ...]", v))
        return d

    @classmethod
    def from_dict(cls, data: object) -> RunConfig:
        if not isinstance(data, dict):
            raise ValueError(f"RunConfig payload must be a JSON object, got {type(data).__name__}")
        payload = cast("dict[str, Any]", data)
        base = cls()
        valid = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(payload) - valid)
        if unknown:
            raise ValueError(f"Unknown RunConfig keys: {unknown}")
        kwargs: dict[str, Any] = {}
        for k, v in payload.items():
            if k in ("seeds", "winsor_q") and isinstance(v, list):
                v = tuple(cast("list[object]", v))
            kwargs[k] = v
        return dataclasses.replace(base, **kwargs)

    def _validate_periods(self) -> None:
        def _d(value: object, name: str) -> dt.date:
            raw = require_str(name, value)
            try:
                return dt.date.fromisoformat(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid ISO date for {name}: {raw!r}") from exc

        data_s = _d(self.data_start, "data_start")
        dev_s = _d(self.dev_start, "dev_start")
        dev_e = _d(self.dev_end, "dev_end")
        lock_s = _d(self.lockbox_start, "lockbox_start")
        lock_e = _d(self.lockbox_end, "lockbox_end")
        syn_s = _d(self.synthetic_start, "synthetic_start")
        syn_e = _d(self.synthetic_end, "synthetic_end")
        live_s = _d(self.live_start, "live_start")
        live_e = _d(self.live_end, "live_end")
        if data_s > dev_s:
            raise ValueError(f"data_start {data_s} > dev_start {dev_s}")
        if dev_s > dev_e:
            raise ValueError(f"dev_start {dev_s} > dev_end {dev_e}")
        if lock_s > lock_e:
            raise ValueError(f"lockbox_start {lock_s} > lockbox_end {lock_e}")
        if dev_e >= lock_s:
            raise ValueError(
                f"Lockbox must be strictly post-dev: dev_end {dev_e} >= lockbox_start {lock_s}"
            )
        if syn_s > syn_e:
            raise ValueError(f"synthetic_start {syn_s} > synthetic_end {syn_e}")
        if live_s > live_e:
            raise ValueError(f"live_start {live_s} > live_end {live_e}")

    def _validate_rolling_geometry(self) -> None:
        window_days = require_int("window_days", self.window_days, minimum=1)
        embargo_days = require_int("embargo_days", self.embargo_days, minimum=0)
        val_days = require_int("val_days", self.val_days, minimum=1)
        min_train_days = require_int("min_train_days", self.min_train_days, minimum=2)
        if window_days - embargo_days - val_days < min_train_days:
            raise ValueError(
                f"Invalid rolling geometry: window {window_days} - embargo "
                f"{embargo_days} - val {val_days} < min_train {min_train_days}"
            )
        require_int("refit_step", self.refit_step, minimum=1)
        seeds_obj = cast("object", self.seeds)
        if not isinstance(seeds_obj, tuple):
            raise ValueError(f"seeds must be a tuple of integers, got {self.seeds!r}")
        if not seeds_obj:
            raise ValueError("seeds must be non-empty")
        seed_items = cast("tuple[object, ...]", seeds_obj)
        if any(not is_strict_int(s) for s in seed_items):
            raise ValueError(f"seeds must be integers, got {self.seeds!r}")
        seeds = [cast("int", s) for s in seed_items]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"seeds must be unique, got {self.seeds}")
        if any(s < 0 for s in seeds):
            raise ValueError("seeds must be non-negative integers")
        require_int("max_epochs", self.max_epochs, minimum=1)
        require_int("patience", self.patience, minimum=1)

    def _validate_model_and_data(self) -> None:
        validate_entity_id(self.entity_id)
        require_int("max_headlines", self.max_headlines, minimum=1, maximum=64)
        require_int("encoder_max_length", self.encoder_max_length, minimum=1)
        require_int("encoder_batch_size", self.encoder_batch_size, minimum=1)
        if require_str("text_encoder", self.text_encoder) not in {"chrono", "hash"}:
            raise ValueError(f"Unknown text_encoder {self.text_encoder!r}")
        d_model = require_int("d_model", self.d_model, minimum=1)
        n_heads = require_int("n_heads", self.n_heads, minimum=1)
        if d_model % n_heads != 0:
            raise ValueError("d_model must be positive and divisible by n_heads")
        require_int("n_plr_freqs", self.n_plr_freqs, minimum=1)
        require_int("d_plr_embed", self.d_plr_embed, minimum=1)
        require_int("k_ensemble", self.k_ensemble, minimum=1)
        require_float("dropout", self.dropout, minimum=0.0, maximum=1.0, strictly_less=True)
        require_float("glm_l2", self.glm_l2, minimum=0.0)
        require_float("eta_half_width", self.eta_half_width, minimum=0.0, strictly_greater=True)
        require_float("lr_neural", self.lr_neural, minimum=0.0, strictly_greater=True)
        require_float("lr_anchor", self.lr_anchor, minimum=0.0, strictly_greater=True)
        require_float("weight_decay", self.weight_decay, minimum=0.0)
        require_float("anchor_weight_decay", self.anchor_weight_decay, minimum=0.0)
        require_float("grad_clip", self.grad_clip, minimum=0.0, strictly_greater=True)
        require_quantile_pair("winsor_q", self.winsor_q, open_bounds=True)
        require_float(
            "min_median_daily_volume",
            self.min_median_daily_volume,
            minimum=0.0,
            strictly_greater=True,
        )
        require_int(
            "max_articles_per_day_synthetic", self.max_articles_per_day_synthetic, minimum=2
        )
        require_int("synthetic_seed", self.synthetic_seed, minimum=0)
        require_bool("verify_rocm_parity", self.verify_rocm_parity)

    def _validate_evaluation(self) -> None:
        require_float(
            "mcs_size",
            self.mcs_size,
            minimum=0.0,
            maximum=1.0,
            strictly_greater=True,
            strictly_less=True,
        )
        require_int("mcs_reps", self.mcs_reps, minimum=1)
        require_int("mcs_block_size", self.mcs_block_size, minimum=1)
        if require_str("mcs_method", self.mcs_method) not in {"max", "r"}:
            raise ValueError("mcs_method must be 'max' or 'r'")
        if require_str("mcs_bootstrap", self.mcs_bootstrap) != "cbb":
            raise ValueError("mcs_bootstrap must be 'cbb'")
        require_int("mcs_seed", self.mcs_seed, minimum=0)
        require_int("dm_horizon", self.dm_horizon, minimum=1)
        require_float(
            "dm_alpha",
            self.dm_alpha,
            minimum=0.0,
            maximum=1.0,
            strictly_greater=True,
            strictly_less=True,
        )
        require_float("calm_degradation_max", self.calm_degradation_max, minimum=0.0)
        require_int("causal_pivots", self.causal_pivots, minimum=1)
        require_int("causal_seed", self.causal_seed, minimum=0)

    def validate(self) -> None:
        """Fail fast on self-inconsistent experiment configuration."""
        self._validate_periods()
        self._validate_rolling_geometry()
        self._validate_model_and_data()
        self._validate_evaluation()

    @property
    def mcs_config(self) -> dict[str, Any]:
        return {
            "size": self.mcs_size,
            "reps": self.mcs_reps,
            "block_size": self.mcs_block_size,
            "method": self.mcs_method,
            "bootstrap": self.mcs_bootstrap,
            "seed": self.mcs_seed,
        }

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()
