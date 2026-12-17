"""Training-array validation, device preparation and deterministic seeding."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from vol_models.exact_glm import ConvexQlikeSpec, FittedConvexQlike
from vol_models.neural.anchored import NeuralVolConfig, qlike_from_predictions
from vol_models.neural.rocm_runtime import configure_accelerator


@dataclass(frozen=True, slots=True)
class PreparedTrainingData:
    dev: torch.device
    glm: FittedConvexQlike
    x_tr: torch.Tensor
    ne_tr: torch.Tensor
    dt_tr: torch.Tensor
    vm_tr: torch.Tensor
    y_tr: torch.Tensor
    x_va: torch.Tensor
    ne_va: torch.Tensor
    dt_va: torch.Tensor
    vm_va: torch.Tensor
    y_va: torch.Tensor
    h_glm_tr: np.ndarray
    h_glm_va: np.ndarray
    step0_train_qlike: float


def set_seeds(seed: int) -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - global seeding for deterministic torch training
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_training_arrays(
    x_market_raw: np.ndarray,
    news_emb: np.ndarray,
    news_dt_hours: np.ndarray,
    news_valid: np.ndarray,
    y_rv: np.ndarray,
    cfg: NeuralVolConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        x_np = np.asarray(x_market_raw, dtype=np.float64)
        ne_np = np.asarray(news_emb, dtype=np.float32)
        dt_np = np.asarray(news_dt_hours, dtype=np.float32)
        y_np = np.asarray(y_rv, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Training arrays must be numeric: {exc}") from exc
    raw_vm = np.asarray(news_valid)
    if raw_vm.dtype != np.bool_:
        raise ValueError(f"news_valid must be a boolean array, got dtype {raw_vm.dtype}")
    vm_np = raw_vm
    if y_np.ndim != 1:
        raise ValueError(f"y_rv must be 1-D, got shape {y_np.shape}")
    n = int(y_np.shape[0])
    if x_np.ndim != 2 or x_np.shape != (n, cfg.n_market_features):
        raise ValueError(f"x_market_raw shape {x_np.shape} != ({n},{cfg.n_market_features})")
    if ne_np.ndim != 3 or ne_np.shape[0] != n or ne_np.shape[2] != cfg.d_text_in:
        raise ValueError(
            f"news_emb shape {ne_np.shape} incompatible with n={n}, d_text_in={cfg.d_text_in}"
        )
    if dt_np.shape != ne_np.shape[:2] or vm_np.shape != ne_np.shape[:2]:
        raise ValueError("news_dt_hours/news_valid shape mismatch")
    if not np.all(np.isfinite(y_np)) or np.any(y_np <= 0.0):
        raise ValueError("y_rv must be finite and strictly positive")
    if not np.all(np.isfinite(x_np)):
        raise ValueError("x_market_raw contains non-finite values")
    clean_valid_emb = np.where(vm_np[..., None], ne_np, 0.0)
    if not np.all(np.isfinite(clean_valid_emb)):
        raise ValueError("Valid news embeddings contain non-finite values")
    if np.any(vm_np):
        valid_dt = dt_np[vm_np]
        if not np.all(np.isfinite(valid_dt)) or np.any(valid_dt < 0.0):
            raise ValueError("Valid news_dt_hours must be finite and non-negative")
    return (x_np, ne_np, dt_np, vm_np, y_np)


def _validate_device_arg(device: torch.device | None) -> torch.device | None:
    device_obj = cast("object", device)
    if device_obj is not None and not isinstance(device_obj, torch.device):
        raise ValueError(f"device must be a torch.device or None, got {device!r}")
    return device_obj


def _resolve_training_device(explicit_device: torch.device | None) -> torch.device:
    if explicit_device is None:
        return configure_accelerator(device_index=0, deterministic=True).device
    if explicit_device.type == "cuda":
        torch.use_deterministic_algorithms(True, warn_only=True)
    return explicit_device


def _prepare_slice_tensors(
    glm: FittedConvexQlike,
    x_np: np.ndarray,
    ne_np: np.ndarray,
    dt_np: np.ndarray,
    vm_np: np.ndarray,
    y_np: np.ndarray,
    *,
    index: slice,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_t = torch.as_tensor(glm.standardizer.transform(x_np[index]), dtype=torch.float32, device=dev)
    ne_t = torch.as_tensor(ne_np[index], dtype=torch.float32, device=dev)
    dt_t = torch.as_tensor(dt_np[index], dtype=torch.float32, device=dev)
    vm_t = torch.as_tensor(vm_np[index], dtype=torch.bool, device=dev)
    y_t = torch.as_tensor(y_np[index], dtype=torch.float64, device=dev)
    return (x_t, ne_t, dt_t, vm_t, y_t)


def prepare_training_data(
    x_market_raw: np.ndarray,
    news_emb: np.ndarray,
    news_dt_hours: np.ndarray,
    news_valid: np.ndarray,
    y_rv: np.ndarray,
    cfg: NeuralVolConfig,
    *,
    embargo_days: int,
    val_days: int,
    device: torch.device | None,
    min_train_days: int,
    glm_l2_penalty: float,
    winsor_q: tuple[float, float],
) -> PreparedTrainingData:
    explicit_device = _validate_device_arg(device)
    x_np, ne_np, dt_np, vm_np, y_np = validate_training_arrays(
        x_market_raw, news_emb, news_dt_hours, news_valid, y_rv, cfg
    )
    n = int(y_np.shape[0])
    cut = n - val_days - embargo_days
    if cut < min_train_days:
        raise ValueError(
            f"Rolling window N={n} too small for min_train={min_train_days},"
            f" embargo={embargo_days}, val={val_days}."
        )
    dev = _resolve_training_device(explicit_device)
    v0 = cut + embargo_days
    glm = ConvexQlikeSpec(
        "inner-anchor",
        l2_penalty=glm_l2_penalty,
        winsor_q=winsor_q,
        eta_half_width=cfg.eta_half_width,
    ).fit(x_np[:cut], y_np[:cut])
    x_tr, ne_tr, dt_tr, vm_tr, y_tr = _prepare_slice_tensors(
        glm, x_np, ne_np, dt_np, vm_np, y_np, index=slice(None, cut), dev=dev
    )
    x_va, ne_va, dt_va, vm_va, y_va = _prepare_slice_tensors(
        glm, x_np, ne_np, dt_np, vm_np, y_np, index=slice(v0, None), dev=dev
    )
    h_glm_va = glm.predict(x_np[v0:])
    h_glm_tr = glm.predict(x_np[:cut])
    step0_train_qlike = float(
        qlike_from_predictions(
            torch.as_tensor(y_np[:cut], dtype=torch.float64),
            torch.as_tensor(h_glm_tr, dtype=torch.float64),
        ).item()
    )
    return PreparedTrainingData(
        dev=dev,
        glm=glm,
        x_tr=x_tr,
        ne_tr=ne_tr,
        dt_tr=dt_tr,
        vm_tr=vm_tr,
        y_tr=y_tr,
        x_va=x_va,
        ne_va=ne_va,
        dt_va=dt_va,
        vm_va=vm_va,
        y_va=y_va,
        h_glm_tr=h_glm_tr,
        h_glm_va=h_glm_va,
        step0_train_qlike=step0_train_qlike,
    )
