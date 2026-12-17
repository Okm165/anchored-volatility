"""Embargoed multi-seed anchored neural trainer: inner split, AdamW groups, loop and diagnostics."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn as nn
from vol_core.validation import is_strict_int, require_float, require_int, require_quantile_pair

from vol_models.neural.anchored import (
    AnchoredNewsVolatilityNet,
    NeuralVolConfig,
    patton_qlike_member_loss,
    qlike_from_predictions,
)
from vol_models.neural.training_data import PreparedTrainingData as _PreparedTrainingData
from vol_models.neural.training_data import prepare_training_data as _prepare_training_data
from vol_models.neural.training_data import set_seeds as _set_seeds

if TYPE_CHECKING:
    from collections.abc import Callable

    from vol_models.exact_glm import FittedConvexQlike


@dataclass(frozen=True, slots=True)
class SeedTrainingDiagnostics:
    seed: int
    epochs_run: int
    best_epoch: int
    initial_val_qlike: float
    best_val_qlike: float
    final_train_qlike: float
    step0_anchor_max_rel_diff: float
    step0_gate_grad: float
    step1_gate: float
    final_gate: float
    final_gate_tanh: float
    member_log_eta_std: float
    step0_loss: float
    max_grad_norm: float
    nan_detected: bool
    val_history: tuple[float, ...] = ()
    member_delta_eta_std: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["val_history"] = list(self.val_history)
        return out


@dataclass(frozen=True, slots=True)
class EpochObservation:
    """Read-only training state handed to an optional per-epoch observer.

    ``epochs_completed == 0`` is the pre-training state, where no optimizer step
    has run and ``train_loss``/``grad_norm``/``eta_train`` are ``None``.  Observers
    may evaluate the model but must not mutate parameters or draw from RNGs.
    """

    epochs_completed: int
    model: AnchoredNewsVolatilityNet
    val_qlike: float
    train_loss: float | None = None
    grad_norm: float | None = None
    eta_train: torch.Tensor | None = None


type EpochObserver = Callable[[EpochObservation], None]


@dataclass(frozen=True, slots=True)
class FittedAnchoredEnsembleFold:
    glm_anchor: FittedConvexQlike
    models: tuple[AnchoredNewsVolatilityNet, ...]
    device: torch.device
    diagnostics: tuple[SeedTrainingDiagnostics, ...] = ()

    @torch.inference_mode()
    def predict(
        self,
        x_market_raw: np.ndarray,
        news_emb: np.ndarray,
        news_dt_hours: np.ndarray,
        news_valid: np.ndarray,
    ) -> np.ndarray:
        if not self.models:
            raise ValueError("Cannot predict with an empty FittedAnchoredEnsembleFold")
        xs_np = self.glm_anchor.standardizer.transform(np.asarray(x_market_raw, dtype=np.float64))
        if xs_np.shape[0] == 0:
            return np.empty((0,), dtype=np.float64)
        xs = torch.as_tensor(xs_np, dtype=torch.float32, device=self.device)
        ne = torch.as_tensor(np.asarray(news_emb), dtype=torch.float32, device=self.device)
        dt = torch.as_tensor(np.asarray(news_dt_hours), dtype=torch.float32, device=self.device)
        vm = torch.as_tensor(np.asarray(news_valid), dtype=torch.bool, device=self.device)
        preds: list[np.ndarray] = []
        for m in self.models:
            m.eval()
            p = m.predict_variance(xs, ne, dt, vm)
            if not bool(torch.isfinite(p).all()):
                raise RuntimeError("Non-finite neural variance prediction at inference")
            preds.append(p.detach().cpu().numpy().astype(np.float64))
        return np.mean(np.stack(preds, axis=0), axis=0)


@dataclass(frozen=True, slots=True)
class _TrainingLoopResult:
    best_state: dict[str, torch.Tensor]
    best_loss: float
    initial_val_loss: float
    best_epoch: int
    step0_gate_grad: float
    step1_gate: float
    max_grad_norm: float
    epochs_run: int
    nan_detected: bool
    val_history: tuple[float, ...]


def _eval_val_qlike(model: AnchoredNewsVolatilityNet, data: _PreparedTrainingData) -> float:
    model.eval()
    with torch.inference_mode():
        h = model.predict_variance(data.x_va, data.ne_va, data.dt_va, data.vm_va)
        return float(qlike_from_predictions(data.y_va, h).item())


def _max_rel_diff(h_pred: np.ndarray, h_ref: np.ndarray) -> float:
    if h_pred.shape != h_ref.shape:
        raise AssertionError(f"Step-0 anchor parity shape {h_pred.shape} != {h_ref.shape}")
    if h_pred.size == 0:
        return 0.0
    return float(np.max(np.abs(h_pred - h_ref) / np.maximum(np.abs(h_ref), 1e-300)))


def _step0_anchor_parity(model: AnchoredNewsVolatilityNet, data: _PreparedTrainingData) -> float:
    model.eval()
    with torch.inference_mode():
        h0_train = (
            model.predict_variance(data.x_tr, data.ne_tr, data.dt_tr, data.vm_tr)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        h0_val = (
            model.predict_variance(data.x_va, data.ne_va, data.dt_va, data.vm_va)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    rel_train = _max_rel_diff(h0_train, data.h_glm_tr)
    rel_val = _max_rel_diff(h0_val, data.h_glm_va)
    rel_diff = max(rel_train, rel_val)
    if not (
        np.allclose(h0_train, data.h_glm_tr, rtol=1e-5, atol=1e-10)
        and np.allclose(h0_val, data.h_glm_va, rtol=1e-5, atol=1e-10)
    ):
        raise AssertionError(
            "Step-0 neural prediction diverged from BFGS convex anchor "
            f"(train rel_diff={rel_train:.3e}, val rel_diff={rel_val:.3e})"
        )
    return rel_diff


def build_adamw_param_groups(
    model: AnchoredNewsVolatilityNet,
    lr_neural: float = 0.001,
    lr_anchor: float = 0.0001,
    weight_decay: float = 0.05,
    anchor_weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Decoupled AdamW groups: 2D+ neural decay, neural no-decay, and low-LR anchor."""
    lr_neural = require_float("lr_neural", lr_neural, minimum=0.0, strictly_greater=True)
    lr_anchor = require_float("lr_anchor", lr_anchor, minimum=0.0, strictly_greater=True)
    weight_decay = require_float("weight_decay", weight_decay, minimum=0.0)
    anchor_weight_decay = require_float("anchor_weight_decay", anchor_weight_decay, minimum=0.0)
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    anchor: list[nn.Parameter] = []
    exempt = ("norm", "bias", "raw_decay", "res_gate", "k_sink", "r_adapter", "frequencies")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("anchor."):
            anchor.append(p)
        elif p.ndim < 2 or any(tok in name for tok in exempt):
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict[str, Any]] = [
        {"params": decay, "lr": lr_neural, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr_neural, "weight_decay": 0.0},
    ]
    if anchor:
        groups.append({"params": anchor, "lr": lr_anchor, "weight_decay": anchor_weight_decay})
    return groups


def _assert_finite(value: float, label: str, *, seed: int, epoch: int) -> None:
    if not math.isfinite(value):
        raise FloatingPointError(f"Non-finite {label} at seed={seed}, epoch={epoch}")


def _optimize_epoch(
    model: AnchoredNewsVolatilityNet,
    opt: torch.optim.Optimizer,
    data: _PreparedTrainingData,
    *,
    epoch: int,
    seed: int,
    grad_clip: float,
) -> tuple[float, float, float | None, float | None, torch.Tensor]:
    model.train()
    opt.zero_grad(set_to_none=True)
    eta_tr = model(data.x_tr, data.ne_tr, data.dt_tr, data.vm_tr)
    loss = patton_qlike_member_loss(eta_tr, data.y_tr)
    loss_val = float(loss.item())
    _assert_finite(loss_val, "training loss", seed=seed, epoch=epoch)
    loss.backward()
    step0_gate_grad: float | None = None
    gate_grad = model.res_gate.grad
    if gate_grad is not None:
        if epoch == 0:
            step0_gate_grad = float(gate_grad.detach().item())
        if not bool(torch.isfinite(gate_grad).all()):
            raise FloatingPointError(f"Non-finite res_gate gradient at seed={seed}, epoch={epoch}")
    gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip).item())
    _assert_finite(gnorm, "gradient norm", seed=seed, epoch=epoch)
    opt.step()
    step1_gate = float(model.res_gate.detach().item()) if epoch == 0 else None
    return (loss_val, gnorm, step0_gate_grad, step1_gate, eta_tr.detach())


def _run_training_loop(
    model: AnchoredNewsVolatilityNet,
    data: _PreparedTrainingData,
    *,
    seed: int,
    max_epochs: int,
    patience: int,
    grad_clip: float,
    lr_neural: float,
    lr_anchor: float,
    weight_decay: float,
    anchor_weight_decay: float,
    on_epoch: EpochObserver | None = None,
) -> _TrainingLoopResult:
    best_loss = _eval_val_qlike(model, data)
    initial_val_loss = best_loss
    if on_epoch is not None:
        on_epoch(EpochObservation(epochs_completed=0, model=model, val_qlike=best_loss))
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0
    opt = torch.optim.AdamW(
        build_adamw_param_groups(
            model,
            lr_neural=lr_neural,
            lr_anchor=lr_anchor,
            weight_decay=weight_decay,
            anchor_weight_decay=anchor_weight_decay,
        )
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs))
    val_history: list[float] = [best_loss]
    step0_gate_grad = float("nan")
    step1_gate = float("nan")
    max_grad_norm = 0.0
    epochs_run = 0
    for epoch in range(max_epochs):
        loss_val, gnorm, epoch_step0_grad, epoch_step1_gate, eta_tr = _optimize_epoch(
            model, opt, data, epoch=epoch, seed=seed, grad_clip=grad_clip
        )
        max_grad_norm = max(max_grad_norm, gnorm)
        if epoch_step0_grad is not None:
            step0_gate_grad = epoch_step0_grad
        if epoch_step1_gate is not None:
            step1_gate = epoch_step1_gate
        sched.step()
        epochs_run = epoch + 1
        vl = _eval_val_qlike(model, data)
        val_history.append(vl)
        _assert_finite(vl, "validation QLIKE", seed=seed, epoch=epoch)
        if on_epoch is not None:
            on_epoch(
                EpochObservation(
                    epochs_completed=epochs_run,
                    model=model,
                    val_qlike=vl,
                    train_loss=loss_val,
                    grad_norm=gnorm,
                    eta_train=eta_tr,
                )
            )
        if vl < best_loss - 1e-06:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    return _TrainingLoopResult(
        best_state=best_state,
        best_loss=best_loss,
        initial_val_loss=initial_val_loss,
        best_epoch=best_epoch,
        step0_gate_grad=step0_gate_grad,
        step1_gate=step1_gate,
        max_grad_norm=max_grad_norm,
        epochs_run=epochs_run,
        nan_detected=False,
        val_history=tuple(val_history),
    )


def _finalize_seed_diagnostics(
    model: AnchoredNewsVolatilityNet,
    data: _PreparedTrainingData,
    loop: _TrainingLoopResult,
    *,
    seed: int,
    step0_anchor_rel_diff: float,
) -> SeedTrainingDiagnostics:
    model.load_state_dict(loop.best_state)
    model.eval()
    with torch.inference_mode():
        eta_va_members = model(data.x_va, data.ne_va, data.dt_va, data.vm_va)
        _eta_anchor_va, delta_va_members = model.forward_components(
            data.x_va, data.ne_va, data.dt_va, data.vm_va
        )
        h_val_best = model.predict_variance(data.x_va, data.ne_va, data.dt_va, data.vm_va)
        best_val_qlike = float(qlike_from_predictions(data.y_va, h_val_best).item())
        if eta_va_members.shape[1] > 1:
            member_eta_std = float(eta_va_members.double().std(dim=1, unbiased=False).mean().item())
        else:
            member_eta_std = 0.0
        if delta_va_members.shape[1] > 1:
            delta_std = float(delta_va_members.double().std(dim=1, unbiased=False).mean().item())
        else:
            delta_std = 0.0
        h_train_best = model.predict_variance(data.x_tr, data.ne_tr, data.dt_tr, data.vm_tr)
        final_train_qlike = float(qlike_from_predictions(data.y_tr, h_train_best).item())
    return SeedTrainingDiagnostics(
        seed=seed,
        epochs_run=loop.epochs_run,
        best_epoch=loop.best_epoch,
        initial_val_qlike=loop.initial_val_loss,
        best_val_qlike=best_val_qlike,
        final_train_qlike=final_train_qlike,
        step0_anchor_max_rel_diff=step0_anchor_rel_diff,
        step0_gate_grad=loop.step0_gate_grad,
        step1_gate=loop.step1_gate,
        final_gate=float(model.res_gate.detach().item()),
        final_gate_tanh=float(torch.tanh(model.res_gate.detach()).item()),
        member_log_eta_std=member_eta_std,
        step0_loss=data.step0_train_qlike,
        max_grad_norm=loop.max_grad_norm,
        nan_detected=loop.nan_detected,
        val_history=loop.val_history,
        member_delta_eta_std=delta_std,
    )


def fit_single_seed(
    seed: int,
    data: _PreparedTrainingData,
    cfg: NeuralVolConfig,
    *,
    max_epochs: int,
    patience: int,
    grad_clip: float,
    lr_neural: float,
    lr_anchor: float,
    weight_decay: float,
    anchor_weight_decay: float,
    on_epoch: EpochObserver | None = None,
) -> tuple[AnchoredNewsVolatilityNet, SeedTrainingDiagnostics]:
    """Train one seed on prepared data; ``on_epoch`` observes without affecting numerics."""
    _set_seeds(seed)
    model = AnchoredNewsVolatilityNet(cfg, eta_ref=data.glm.eta_ref).to(data.dev)
    model.load_anchor_from_glm(data.glm, freeze_anchor=False)
    rel_diff = _step0_anchor_parity(model, data)
    loop = _run_training_loop(
        model,
        data,
        seed=seed,
        max_epochs=max_epochs,
        patience=patience,
        grad_clip=grad_clip,
        lr_neural=lr_neural,
        lr_anchor=lr_anchor,
        weight_decay=weight_decay,
        anchor_weight_decay=anchor_weight_decay,
        on_epoch=on_epoch,
    )
    diag = _finalize_seed_diagnostics(model, data, loop, seed=seed, step0_anchor_rel_diff=rel_diff)
    return (model, diag)


def _validate_fit_args(
    *,
    seeds: tuple[int, ...],
    embargo_days: int,
    val_days: int,
    max_epochs: int,
    patience: int,
    min_train_days: int,
    lr_neural: float,
    lr_anchor: float,
    weight_decay: float,
    anchor_weight_decay: float,
    grad_clip: float,
    glm_l2_penalty: float,
    winsor_q: tuple[float, float],
) -> None:
    seeds_obj = cast("object", seeds)
    if not isinstance(seeds_obj, tuple) or not seeds_obj:
        raise ValueError("seeds must be non-empty (a tuple of non-negative integers)")
    seed_items = cast("tuple[object, ...]", seeds_obj)
    if any(not is_strict_int(s) or s < 0 for s in seed_items):
        raise ValueError("seeds must be non-negative integers")
    seed_values = [cast("int", s) for s in seed_items]
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")
    require_int("embargo_days", embargo_days, minimum=0)
    require_int("val_days", val_days, minimum=1)
    require_int("min_train_days", min_train_days, minimum=2)
    require_int("max_epochs", max_epochs, minimum=1)
    require_int("patience", patience, minimum=1)
    require_float("lr_neural", lr_neural, minimum=0.0, strictly_greater=True)
    require_float("lr_anchor", lr_anchor, minimum=0.0, strictly_greater=True)
    require_float("weight_decay", weight_decay, minimum=0.0)
    require_float("anchor_weight_decay", anchor_weight_decay, minimum=0.0)
    require_float("grad_clip", grad_clip, minimum=0.0, strictly_greater=True)
    require_float("glm_l2_penalty", glm_l2_penalty, minimum=0.0)
    require_quantile_pair("winsor_q", winsor_q)


def fit_embargoed_multiseed_fold(
    x_market_raw: np.ndarray,
    news_emb: np.ndarray,
    news_dt_hours: np.ndarray,
    news_valid: np.ndarray,
    y_rv: np.ndarray,
    cfg: NeuralVolConfig,
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55),
    embargo_days: int = 22,
    val_days: int = 200,
    max_epochs: int = 80,
    patience: int = 15,
    device: torch.device | None = None,
    min_train_days: int = 252,
    lr_neural: float = 0.001,
    lr_anchor: float = 0.0001,
    weight_decay: float = 0.05,
    anchor_weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    glm_l2_penalty: float = 0.01,
    winsor_q: tuple[float, float] = (0.005, 0.995),
) -> FittedAnchoredEnsembleFold:
    """Fit K seeds on inner train [0, cut), embargo [cut, cut+embargo), validate [cut+embargo, n).

    The inner convex anchor and FoldStandardizer are fitted on ``[0, cut)`` only;
    no validation/test information enters preprocessing or model fitting.
    """
    _validate_fit_args(
        seeds=seeds,
        embargo_days=embargo_days,
        val_days=val_days,
        max_epochs=max_epochs,
        patience=patience,
        min_train_days=min_train_days,
        lr_neural=lr_neural,
        lr_anchor=lr_anchor,
        weight_decay=weight_decay,
        anchor_weight_decay=anchor_weight_decay,
        grad_clip=grad_clip,
        glm_l2_penalty=glm_l2_penalty,
        winsor_q=winsor_q,
    )
    data = _prepare_training_data(
        x_market_raw,
        news_emb,
        news_dt_hours,
        news_valid,
        y_rv,
        cfg,
        embargo_days=embargo_days,
        val_days=val_days,
        device=device,
        min_train_days=min_train_days,
        glm_l2_penalty=glm_l2_penalty,
        winsor_q=winsor_q,
    )
    trained: list[AnchoredNewsVolatilityNet] = []
    diags: list[SeedTrainingDiagnostics] = []
    for seed in seeds:
        model, diag = fit_single_seed(
            seed,
            data,
            cfg,
            max_epochs=max_epochs,
            patience=patience,
            grad_clip=grad_clip,
            lr_neural=lr_neural,
            lr_anchor=lr_anchor,
            weight_decay=weight_decay,
            anchor_weight_decay=anchor_weight_decay,
        )
        trained.append(model)
        diags.append(diag)
    return FittedAnchoredEnsembleFold(
        glm_anchor=data.glm, models=tuple(trained), device=data.dev, diagnostics=tuple(diags)
    )
