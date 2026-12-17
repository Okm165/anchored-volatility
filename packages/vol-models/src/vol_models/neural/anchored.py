"""AnchoredNewsVolatilityNet: PLR + decayed cross-attention + TabM-mini + skip anchor.

Architecture (final model contract):
  * FoldStandardizer -> standardized 8 market features shared 1:1 with convex GLM.
  * Warm-started BFGS QLIKE Gamma-GLM anchor (nn.Linear, low LR, L2=1e-2).
  * Periodic Numerical Embeddings (PLR) -> market_state.
  * Frozen L2-normalized ChronoBERT headline embeddings -> pre-projection NaN
    sanitizer -> Linear(768,D, bias=False) -> continuous-time multi-head
    cross-attention with Pre-RMSNorm, per-head QK-RMSNorm, per-head learnable
    decay bias and a learned null key paired with an exact zero value sink ->
    Pre-RMSNorm SwiGLU (all bias=False so zero news days stay exact zero).
  * TabM-mini implicit ensemble (K=16 rank-1 normal adapters, shared residual MLP,
    K independent heads) trained with average per-member QLIKE loss (prevents
    collapse) and aggregated at inference in variance space (arithmetic mean of
    exp(eta_k), avoiding Jensen downward bias).
  * Zero-initialized tanh gate: step-0 predictions are the BFGS convex anchor
    exactly; at gamma=0 the gate gradient is sech^2(0)*delta_eta = delta_eta != 0
    so the news branch wakes up at step 1.
  * Forward pass executes in float32; QLIKE loss and variance-space aggregation
    execute in float64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
from vol_core.validation import require_bool, require_float, require_int
from vol_core.values import coerce_finite_float

from vol_models.neural.layers import (
    ContinuousTimeNewsCrossAttention,
    PeriodicNumericalEmbedding,
    SwiGLUBlock,
    TabMMiniHead,
)

if TYPE_CHECKING:
    from vol_models.exact_glm import FittedConvexQlike


@dataclass(frozen=True, slots=True)
class NeuralVolConfig:
    n_market_features: int = 8
    d_text_in: int = 768
    d_model: int = 64
    n_heads: int = 4
    n_plr_freqs: int = 16
    d_plr_embed: int = 8
    k_ensemble: int = 16
    dropout: float = 0.2
    eta_half_width: float = 8.0

    def __post_init__(self) -> None:
        for name in (
            "n_market_features",
            "d_text_in",
            "d_model",
            "n_heads",
            "n_plr_freqs",
            "d_plr_embed",
            "k_ensemble",
        ):
            require_int(name, getattr(self, name), minimum=1)
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        require_float("dropout", self.dropout, minimum=0.0, maximum=1.0, strictly_less=True)
        require_float("eta_half_width", self.eta_half_width, minimum=0.0, strictly_greater=True)


class AnchoredNewsVolatilityNet(nn.Module):
    eta_ref: torch.Tensor

    def __init__(self, cfg: NeuralVolConfig, eta_ref: float = -9.0) -> None:
        super().__init__()
        if coerce_finite_float(eta_ref) is None:
            raise ValueError("eta_ref must be finite")
        self.cfg = cfg
        self.register_buffer("eta_ref", torch.tensor(float(eta_ref), dtype=torch.float64))
        self.anchor = nn.Linear(cfg.n_market_features, 1, bias=True)
        self.plr = PeriodicNumericalEmbedding(
            cfg.n_market_features, cfg.n_plr_freqs, cfg.d_plr_embed
        )
        self.market_proj = nn.Sequential(
            nn.Linear(cfg.n_market_features * cfg.d_plr_embed, cfg.d_model),
            nn.RMSNorm(cfg.d_model),
            nn.SiLU(),
        )
        self.news_proj = nn.Linear(cfg.d_text_in, cfg.d_model, bias=False)
        self.news_xattn = ContinuousTimeNewsCrossAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.news_ffn = SwiGLUBlock(cfg.d_model, hidden_mult=2.0, dropout=cfg.dropout)
        self.head = TabMMiniHead(2 * cfg.d_model, cfg.d_model, cfg.k_ensemble, cfg.dropout)
        self.res_gate = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def load_anchor_from_glm(self, glm: FittedConvexQlike, freeze_anchor: bool = False) -> None:
        beta = np.asarray(glm.beta, dtype=np.float64)
        expected_dim = self.cfg.n_market_features + 1
        if beta.ndim != 1 or beta.shape[0] != expected_dim:
            raise ValueError(
                f"Anchor GLM beta shape {beta.shape} != ({expected_dim},) for "
                f"n_market_features={self.cfg.n_market_features}"
            )
        if not np.all(np.isfinite(beta)):
            raise ValueError("Anchor GLM beta contains non-finite values")
        if coerce_finite_float(glm.eta_ref) is None:
            raise ValueError("Anchor GLM eta_ref is non-finite")
        glm_half_width = coerce_finite_float(getattr(glm, "eta_half_width", None))
        if glm_half_width is None:
            raise ValueError("Anchor GLM eta_half_width is missing or non-finite")
        if glm_half_width != float(self.cfg.eta_half_width):
            raise ValueError(
                f"Anchor GLM eta_half_width {float(glm_half_width)} != "
                f"model config eta_half_width {float(self.cfg.eta_half_width)}"
            )
        require_bool("freeze_anchor", freeze_anchor)
        std = glm.standardizer
        for arr_name, raw_arr in (
            ("mean", std.mean),
            ("scale", std.scale),
            ("clip_lo", std.clip_lo),
            ("clip_hi", std.clip_hi),
        ):
            arr_obj = cast("object", raw_arr)
            if not isinstance(arr_obj, np.ndarray) or cast(
                "npt.NDArray[np.float64]", arr_obj
            ).shape != (self.cfg.n_market_features,):
                raise ValueError(
                    "Anchor GLM standardizer dimensions do not match n_market_features="
                    f"{self.cfg.n_market_features}"
                )
            arr = cast("npt.NDArray[np.float64]", arr_obj)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Anchor GLM standardizer {arr_name} contains non-finite values")
        if not np.all(std.scale > 0.0):
            raise ValueError("Anchor GLM standardizer scale must be strictly positive")
        if np.any(std.clip_lo > std.clip_hi):
            raise ValueError("Anchor GLM standardizer clip bounds are inverted")
        self.eta_ref.fill_(float(glm.eta_ref))
        with torch.no_grad():
            self.anchor.bias.copy_(
                torch.tensor(
                    [beta[0]], dtype=self.anchor.bias.dtype, device=self.anchor.bias.device
                )
            )
            self.anchor.weight.copy_(
                torch.as_tensor(
                    beta[1:], dtype=self.anchor.weight.dtype, device=self.anchor.weight.device
                ).unsqueeze(0)
            )
            self.res_gate.zero_()
        for p in self.anchor.parameters():
            p.requires_grad_(not freeze_anchor)

    def _validate_inputs(
        self,
        x_market_std: torch.Tensor,
        news_emb: torch.Tensor,
        news_dt_hours: torch.Tensor,
        news_valid: torch.Tensor,
    ) -> None:
        if not x_market_std.is_floating_point():
            raise ValueError("x_market_std must be a floating-point tensor")
        if x_market_std.ndim != 2 or x_market_std.shape[1] != self.cfg.n_market_features:
            raise ValueError(
                f"x_market_std must be (B,{self.cfg.n_market_features}), "
                f"got {tuple(x_market_std.shape)}"
            )
        if news_emb.ndim != 3 or news_emb.shape[2] != self.cfg.d_text_in:
            raise ValueError(
                f"news_emb must be (B,L,{self.cfg.d_text_in}), got {tuple(news_emb.shape)}"
            )
        bsz = x_market_std.shape[0]
        if news_emb.shape[1] > 64:
            raise ValueError("news_emb sequence length must be <= 64 headlines")
        if (
            news_emb.shape[0] != bsz
            or news_dt_hours.shape != news_emb.shape[:2]
            or news_valid.shape != news_emb.shape[:2]
        ):
            raise ValueError("Inconsistent batch dimensions for news tensors")
        if news_valid.dtype != torch.bool:
            raise ValueError("news_valid must be a boolean tensor")
        if not bool(torch.isfinite(x_market_std).all()):
            raise ValueError("x_market_std contains non-finite values")
        clean_valid_emb = torch.where(
            news_valid.unsqueeze(-1), news_emb, torch.zeros_like(news_emb)
        )
        if not bool(torch.isfinite(clean_valid_emb).all()):
            raise ValueError("Valid news embeddings contain non-finite values")
        if bool(news_valid.any()):
            valid_dt = news_dt_hours[news_valid]
            if not bool(torch.isfinite(valid_dt).all()) or bool((valid_dt < 0.0).any()):
                raise ValueError("Valid news_dt_hours must be finite and non-negative")

    def forward_components(
        self,
        x_market_std: torch.Tensor,
        news_emb: torch.Tensor,
        news_dt_hours: torch.Tensor,
        news_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(eta_anchor, delta_eta)`` before the gated residual combination."""
        self._validate_inputs(x_market_std, news_emb, news_dt_hours, news_valid)
        neural_dtype = self.plr.frequencies.dtype
        x_market_neural = x_market_std.to(dtype=neural_dtype)
        eta_anchor = self.anchor(x_market_neural)
        clean_news_emb = torch.where(
            news_valid.unsqueeze(-1), news_emb, torch.zeros_like(news_emb)
        ).to(dtype=neural_dtype)
        clean_dt = torch.where(news_valid, news_dt_hours, torch.zeros_like(news_dt_hours)).to(
            dtype=neural_dtype
        )
        market_state = self.market_proj(self.plr(x_market_neural))
        news_tokens = self.news_proj(clean_news_emb)
        news_ctx = self.news_ffn(self.news_xattn(market_state, news_tokens, clean_dt, news_valid))
        fused = torch.cat([market_state, news_ctx], dim=-1)
        delta_eta = self.head(fused)
        return eta_anchor, delta_eta

    def forward(
        self,
        x_market_std: torch.Tensor,
        news_emb: torch.Tensor,
        news_dt_hours: torch.Tensor,
        news_valid: torch.Tensor,
    ) -> torch.Tensor:
        eta_anchor, delta_eta = self.forward_components(
            x_market_std, news_emb, news_dt_hours, news_valid
        )
        eta = eta_anchor + torch.tanh(self.res_gate) * delta_eta
        eta_ref = float(self.eta_ref.item())
        lo = eta_ref - self.cfg.eta_half_width
        hi = eta_ref + self.cfg.eta_half_width
        return eta.clamp(min=lo, max=hi)

    @torch.inference_mode()
    def predict_variance(
        self,
        x_market_std: torch.Tensor,
        news_emb: torch.Tensor,
        news_dt_hours: torch.Tensor,
        news_valid: torch.Tensor,
    ) -> torch.Tensor:
        eta_members = self.forward(x_market_std, news_emb, news_dt_hours, news_valid)
        return torch.exp(eta_members.double()).mean(dim=-1)


def patton_qlike_member_loss(eta_members: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Average of K independent Patton QLIKE losses (prevents ensemble collapse)."""
    if eta_members.ndim != 2 or eta_members.shape[1] < 1:
        raise ValueError(f"eta_members must be (B,K) with K>=1, got {tuple(eta_members.shape)}")
    eta = eta_members.double()
    y = y_true.double()
    if y.ndim == 1:
        if y.shape[0] != eta.shape[0]:
            raise ValueError("y_true length must match eta_members batch dimension")
        y = y.unsqueeze(-1)
    elif y.shape != eta.shape:
        raise ValueError(f"y_true shape {tuple(y.shape)} incompatible with {tuple(eta.shape)}")
    if not bool(torch.isfinite(y).all()):
        raise ValueError("y_true must be finite")
    if not bool(torch.isfinite(eta).all()):
        raise ValueError("eta_members must be finite")
    y = y.clamp_min(1e-12)
    return (y * torch.exp(-eta) - torch.log(y) + eta - 1.0).mean()


def qlike_from_predictions(y_true: torch.Tensor, h_pred: torch.Tensor) -> torch.Tensor:
    y = y_true.double()
    h = h_pred.double()
    if y.shape != h.shape:
        raise ValueError(f"y_true shape {tuple(y.shape)} != h_pred shape {tuple(h.shape)}")
    if not bool(torch.isfinite(y).all()) or bool((y <= 0.0).any()):
        raise ValueError("y_true must be finite and strictly positive")
    if not bool(torch.isfinite(h).all()) or bool((h <= 0.0).any()):
        raise ValueError("h_pred must be finite and strictly positive")
    r = y / h
    return (r - torch.log(r) - 1.0).mean()
