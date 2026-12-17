"""Neural building blocks: PLR embeddings, SwiGLU, decayed cross-attention, TabM head."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from vol_core.validation import is_strict_int, require_float, require_int

from vol_models.neural.rocm_runtime import safe_sdpa_context


class PeriodicNumericalEmbedding(nn.Module):
    """PLR numerical embeddings: per-feature trainable Fourier frequencies + Linear + SiLU."""

    def __init__(
        self,
        n_features: int,
        n_frequencies: int = 16,
        d_embedding: int = 8,
        init_scale: float = 0.25,
    ) -> None:
        super().__init__()
        n_features = require_int("n_features", n_features, minimum=1)
        n_frequencies = require_int("n_frequencies", n_frequencies, minimum=1)
        d_embedding = require_int("d_embedding", d_embedding, minimum=1)
        scale = require_float("init_scale", init_scale, minimum=0.0, strictly_greater=True)
        self.n_features = n_features
        self.n_frequencies = n_frequencies
        self.d_embedding = d_embedding
        self.frequencies = nn.Parameter(torch.randn(n_features, n_frequencies) * scale)
        self.weight = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_embedding))
        self.bias = nn.Parameter(torch.zeros(n_features, d_embedding))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = (2.0 * math.pi) * x.unsqueeze(-1) * self.frequencies.unsqueeze(0)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        embedded = torch.einsum("bfk,fkd->bfd", periodic, self.weight) + self.bias.unsqueeze(0)
        return F.silu(embedded).flatten(start_dim=1)


class SwiGLUBlock(nn.Module):
    """Pre-RMSNorm SwiGLU residual block with bias=False (preserves exact zero vectors)."""

    def __init__(self, d_model: int, hidden_mult: float = 2.0, dropout: float = 0.2) -> None:
        super().__init__()
        d_model = require_int("SwiGLUBlock d_model", d_model, minimum=1)
        hm = require_float(
            "SwiGLUBlock hidden_mult", hidden_mult, minimum=0.0, strictly_greater=True
        )
        drop = require_float(
            "SwiGLUBlock dropout", dropout, minimum=0.0, maximum=1.0, strictly_less=True
        )
        d_hidden = int(d_model * hm)
        if d_hidden < 1:
            raise ValueError("SwiGLUBlock hidden dimension must be >= 1")
        self.norm = nn.RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w_down(F.silu(gate) * up))


class ContinuousTimeNewsCrossAttention(nn.Module):
    """Single-query regime-conditioned cross-attention with decay bias and zero-value sink.

    Per-head QK-RMSNorm normalizes each head slice of shape ``head_dim`` using
    shared learnable gain vectors (one ``head_dim`` gain vector for Q and one
    for K, broadcast across heads), matching the compact reference spec.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        attn_dropout: float = 0.2,
        half_lives: tuple[float, float] = (1.0, 48.0),
    ) -> None:
        super().__init__()
        if (
            not is_strict_int(d_model)
            or not is_strict_int(n_heads)
            or d_model < 1
            or n_heads < 1
            or d_model % n_heads != 0
        ):
            raise ValueError("d_model must be positive and divisible by n_heads.")
        drop = require_float(
            "attn_dropout", attn_dropout, minimum=0.0, maximum=1.0, strictly_less=True
        )
        hl_obj = cast("object", half_lives)
        if not isinstance(hl_obj, tuple):
            raise ValueError("half_lives must be a positive (min, max) pair")
        hl_items = cast("tuple[object, ...]", hl_obj)
        if len(hl_items) != 2:
            raise ValueError("half_lives must be a positive (min, max) pair")
        try:
            hl_lo = require_float("half_lives min", hl_items[0], minimum=0.0, strictly_greater=True)
            hl_hi = require_float("half_lives max", hl_items[1], minimum=0.0, strictly_greater=True)
        except ValueError as exc:
            raise ValueError("half_lives must be a positive (min, max) pair") from exc
        if hl_lo > hl_hi:
            raise ValueError("half_lives must be a positive (min, max) pair")
        if hl_lo < 1e-3 or hl_hi > 1e6:
            raise ValueError(
                "half_lives must lie within the numerically supported range [1e-3, 1e6] hours"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_dropout = drop
        self.norm_q = nn.RMSNorm(d_model)
        self.norm_kv = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_head_norm = nn.RMSNorm(self.head_dim)
        self.k_head_norm = nn.RMSNorm(self.head_dim)
        self.k_sink = nn.Parameter(torch.randn(1, n_heads, 1, self.head_dim) * 0.02)
        init_hl = torch.logspace(math.log10(hl_lo), math.log10(hl_hi), n_heads)
        raw_decay = torch.log(torch.expm1(math.log(2.0) / init_hl))
        if not bool(torch.isfinite(raw_decay).all()):
            raise ValueError("half_lives produce non-finite initial decay parameters")
        self.raw_decay = nn.Parameter(raw_decay)

    def _validate_forward_inputs(
        self,
        market_query: torch.Tensor,
        news_tokens: torch.Tensor,
        dt_hours: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[int, int]:
        if market_query.ndim != 2 or market_query.shape[1] != self.d_model:
            raise ValueError(
                f"market_query must be (B,{self.d_model}), got {tuple(market_query.shape)}"
            )
        if news_tokens.ndim != 3:
            raise ValueError(
                f"news_tokens must be (B,L,{self.d_model}), got {tuple(news_tokens.shape)}"
            )
        bsz, seq_len, d_model = news_tokens.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected news token dim {self.d_model}, got {d_model}")
        if market_query.shape[0] != bsz:
            raise ValueError("market_query and news_tokens batch sizes differ")
        if seq_len > 64:
            raise ValueError("news_tokens sequence length must be <= 64 headlines")
        if dt_hours.shape != (bsz, seq_len) or valid_mask.shape != (bsz, seq_len):
            raise ValueError("dt_hours/valid_mask shape mismatch with news_tokens")
        if valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be a boolean tensor")
        if not bool(torch.isfinite(market_query).all()):
            raise ValueError("market_query contains non-finite values")
        return (bsz, seq_len)

    def _attention_bias(
        self,
        valid_bool: torch.Tensor,
        dt_hours: torch.Tensor,
        q: torch.Tensor,
        bsz: int,
        seq_len: int,
    ) -> torch.Tensor:
        decay = F.softplus(self.raw_decay.to(dtype=q.dtype)).view(1, self.n_heads, 1, 1)
        dt_cast = dt_hours.to(dtype=q.dtype)
        if bool(valid_bool.any()):
            valid_dt = dt_cast[valid_bool]
            if not bool(torch.isfinite(valid_dt).all()) or bool((valid_dt < 0.0).any()):
                raise ValueError("Valid dt_hours must be finite, non-negative and fit model dtype")
        dt_clean = torch.where(valid_bool, dt_cast, torch.zeros_like(dt_cast)).reshape(
            bsz, 1, 1, seq_len
        )
        valid_4d = valid_bool.reshape(bsz, 1, 1, seq_len)
        news_bias = torch.where(
            valid_4d,
            -decay * dt_clean,
            torch.full(
                (bsz, self.n_heads, 1, seq_len),
                float("-inf"),
                device=q.device,
                dtype=q.dtype,
            ),
        )
        return torch.cat(
            [
                torch.zeros(bsz, self.n_heads, 1, 1, device=q.device, dtype=q.dtype),
                news_bias,
            ],
            dim=-1,
        )

    def forward(
        self,
        market_query: torch.Tensor,
        news_tokens: torch.Tensor,
        dt_hours: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = self._validate_forward_inputs(
            market_query, news_tokens, dt_hours, valid_mask
        )
        if bsz == 0:
            return torch.empty(
                (0, self.d_model), dtype=news_tokens.dtype, device=news_tokens.device
            )
        valid_bool = valid_mask.contiguous()
        clean_news_tokens = torch.where(
            valid_bool.unsqueeze(-1), news_tokens, torch.zeros_like(news_tokens)
        )
        if not bool(torch.isfinite(clean_news_tokens).all()):
            raise ValueError("Valid news_tokens contain non-finite values")
        q = self.q_head_norm(
            self.q_proj(self.norm_q(market_query))
            .view(bsz, 1, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        news_cast = clean_news_tokens.to(dtype=q.dtype)
        if not bool(torch.isfinite(news_cast).all()):
            raise ValueError("news_tokens overflow model dtype")
        kv_norm = self.norm_kv(news_cast)
        k_news = self.k_head_norm(
            self.k_proj(kv_norm).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        )
        v_news = (
            self.v_proj(kv_norm).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        )
        k_sink = self.k_head_norm(self.k_sink).expand(bsz, -1, -1, -1)
        v_sink = torch.zeros(bsz, self.n_heads, 1, self.head_dim, device=q.device, dtype=q.dtype)
        k_full = torch.cat([k_sink, k_news], dim=2)
        v_full = torch.cat([v_sink, v_news], dim=2)
        attn_bias = self._attention_bias(valid_bool, dt_hours, q, bsz, seq_len)
        with safe_sdpa_context(q.device):
            out = F.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                attn_mask=attn_bias,
                dropout_p=self.attn_dropout if self.training else 0.0,
                is_causal=False,
            )
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, self.d_model))


class TabMMiniHead(nn.Module):
    """TabM-mini implicit ensemble: K rank-1 adapters sharing one Pre-RMSNorm residual MLP."""

    def __init__(
        self, d_in: int, d_hidden: int = 64, k_members: int = 16, dropout: float = 0.2
    ) -> None:
        super().__init__()
        d_in = require_int("d_in", d_in, minimum=1)
        d_hidden = require_int("d_hidden", d_hidden, minimum=1)
        k_members = require_int("k_members", k_members, minimum=1)
        drop = require_float("dropout", dropout, minimum=0.0, maximum=1.0, strictly_less=True)
        self.k_members = k_members
        self.d_in = d_in
        self.r_adapter = nn.Parameter(1.0 + 0.1 * torch.randn(k_members, d_in))
        self.norm1 = nn.RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.drop1 = nn.Dropout(drop)
        self.norm2 = nn.RMSNorm(d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop2 = nn.Dropout(drop)
        self.head_weight = nn.Parameter(torch.empty(k_members, d_hidden))
        self.head_bias = nn.Parameter(torch.zeros(k_members))
        nn.init.normal_(self.head_weight, mean=0.0, std=1.0 / math.sqrt(d_hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x).unsqueeze(1) * self.r_adapter.unsqueeze(0)
        h = self.drop1(F.silu(self.fc1(h)))
        h = h + self.drop2(F.silu(self.fc2(self.norm2(h))))
        return torch.einsum("bkd,kd->bk", h, self.head_weight) + self.head_bias.unsqueeze(0)
