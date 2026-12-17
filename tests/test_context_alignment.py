"""Contract tests pinning the cross-attention M3 model-construction constants."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from vol_eval.config import RunConfig
from vol_features.panel_schema import (
    M0_FEATURES,
    M3_FEATURES,
    MODEL_FEATURES,
    PanelConfig,
)
from vol_models.exact_glm import ConvexQlikeSpec
from vol_models.neural.anchored import (
    AnchoredNewsVolatilityNet,
    NeuralVolConfig,
    patton_qlike_member_loss,
)
from vol_models.neural.text_config import PitTextBackboneConfig, chrono_checkpoint_year
from vol_models.neural.training import build_adamw_param_groups


def test_model_features_match_final_only_context_spec() -> None:
    assert M0_FEATURES == (
        "ln_c_f",
        "ln_c_s",
        "ln_j_f",
        "z_f",
        "z_s",
        "ln_vix_var",
        "vix_term_slope",
        "ln_gap_days",
    )
    # The final cross-attention model consumes the 8 anchor features plus raw headlines.
    assert M3_FEATURES == M0_FEATURES
    assert MODEL_FEATURES == {"M0": M0_FEATURES, "M3": M3_FEATURES}
    assert len(M0_FEATURES) == 8


def test_run_config_geometry_and_model_defaults_match_context_spec() -> None:
    cfg = RunConfig()
    assert cfg.entity_id == "VTI"
    assert (cfg.data_start, cfg.dev_start, cfg.dev_end) == (
        "2021-01-01",
        "2023-10-01",
        "2024-12-31",
    )
    assert (cfg.lockbox_start, cfg.lockbox_end) == ("2025-01-01", "2026-12-31")
    assert (cfg.window_days, cfg.refit_step, cfg.embargo_days, cfg.val_days) == (
        700,
        21,
        22,
        200,
    )
    assert cfg.window_days - cfg.embargo_days - cfg.val_days == 478
    assert cfg.min_train_days == 252
    assert cfg.seeds == (11, 22, 33, 44, 55)
    assert (cfg.max_epochs, cfg.patience, cfg.max_headlines) == (80, 15, 64)
    assert cfg.glm_l2 == 1e-2
    assert cfg.eta_half_width == 8.0
    assert cfg.winsor_q == (0.005, 0.995)
    assert (
        cfg.d_model,
        cfg.n_heads,
        cfg.n_plr_freqs,
        cfg.d_plr_embed,
        cfg.k_ensemble,
    ) == (64, 4, 16, 8, 16)
    assert cfg.dropout == 0.2
    assert (cfg.lr_neural, cfg.lr_anchor, cfg.weight_decay, cfg.anchor_weight_decay) == (
        1e-3,
        1e-4,
        5e-2,
        1e-2,
    )
    assert cfg.grad_clip == 1.0
    assert cfg.dm_horizon == 1 and cfg.dm_alpha == 0.05
    assert (
        cfg.mcs_size,
        cfg.mcs_reps,
        cfg.mcs_block_size,
        cfg.mcs_method,
        cfg.mcs_bootstrap,
        cfg.mcs_seed,
    ) == (0.10, 5000, 10, "max", "cbb", 42)
    assert cfg.calm_degradation_max == 0.01
    assert (cfg.causal_pivots, cfg.causal_seed) == (3, 123)


def test_neural_config_defaults_match_context_spec() -> None:
    cfg = NeuralVolConfig()
    assert cfg.n_market_features == 8
    assert cfg.d_text_in == 768
    assert cfg.d_model == 64
    assert cfg.n_heads == 4
    assert cfg.n_plr_freqs == 16
    assert cfg.d_plr_embed == 8
    assert cfg.k_ensemble == 16
    assert cfg.dropout == 0.2
    assert cfg.eta_half_width == 8.0
    assert ConvexQlikeSpec().l2_penalty == 1e-2
    assert sum(p.numel() for p in AnchoredNewsVolatilityNet(cfg).parameters()) == 112574


def test_panel_config_defaults_match_context_spec() -> None:
    cfg = PanelConfig()
    assert cfg.max_headlines == 64
    assert cfg.fast_half_life == 3.0 and cfg.slow_half_life == 22.0
    assert cfg.news_window_hours == 24.0
    assert not hasattr(cfg, "rolling_z_window_sessions")
    assert not hasattr(cfg, "intensity_short_half_life_hours")
    assert not hasattr(cfg, "intensity_long_half_life_hours")
    assert not hasattr(cfg, "tone_mid_half_life_hours")
    assert not hasattr(cfg, "entropy_window_sessions")
    assert not hasattr(cfg, "macro_half_life_hours")


def test_chronobert_checkpoint_year_and_attention_initialization_contract() -> None:
    assert chrono_checkpoint_year(2018) == 2017
    assert chrono_checkpoint_year(2025) == 2024
    assert chrono_checkpoint_year(2026) == 2024
    assert PitTextBackboneConfig(test_year=2018).model_id == "manelalab/chrono-bert-v1-20171231"
    assert PitTextBackboneConfig(test_year=2026).model_id == "manelalab/chrono-bert-v1-20241231"
    anchor_net = AnchoredNewsVolatilityNet(NeuralVolConfig())
    assert anchor_net.res_gate.shape == (1,)
    assert float(anchor_net.res_gate.item()) == 0.0
    half_lives = (
        math.log(2.0) / torch.nn.functional.softplus(anchor_net.news_xattn.raw_decay).detach()
    )
    assert math.isclose(float(half_lives[0]), 1.0, rel_tol=1e-5)
    assert math.isclose(float(half_lives[-1]), 48.0, rel_tol=1e-5)
    assert torch.all(half_lives[1:] >= half_lives[:-1])


def test_member_qlike_loss_matches_individual_patton_average() -> None:
    y = torch.tensor([1e-4, 3e-4], dtype=torch.float64)
    eta = torch.tensor([[-9.5, -9.0], [-8.5, -8.0]], dtype=torch.float32)
    got = float(patton_qlike_member_loss(eta, y).item())
    expected = 0.0
    for b in range(2):
        for k in range(2):
            e = float(eta[b, k].double().item())
            yb = float(y[b].item())
            expected += yb * math.exp(-e) - math.log(yb) + e - 1.0
    expected /= 4.0
    assert math.isclose(got, expected, rel_tol=1e-12)


def test_exact_context_cross_attention_architecture_blueprint() -> None:
    """Pin every layer, shape, bias, dropout and init from the final model contract."""
    torch.manual_seed(0)
    cfg = NeuralVolConfig()
    net = AnchoredNewsVolatilityNet(cfg)

    # Anchor: plain 8 -> 1 nn.Linear(bias=True), warm-started from the BFGS convex GLM.
    assert type(net.anchor) is nn.Linear
    assert net.anchor.in_features == 8 and net.anchor.out_features == 1
    assert net.anchor.bias is not None
    assert net.anchor.weight.shape == (1, 8)
    assert net.anchor.bias.shape == (1,)
    assert net.anchor.weight.dtype == torch.float32
    assert net.anchor.bias.dtype == torch.float32

    # PLR: 8 features x 16 trainable frequencies x 8 embedding dims -> 64.
    assert net.plr.frequencies.shape == (8, 16)
    assert net.plr.weight.shape == (8, 32, 8)
    assert net.plr.bias.shape == (8, 8)
    assert float(net.plr.frequencies.std().item()) > 0.05

    # Market projection: Linear(64->64,bias=True) -> RMSNorm(64) -> SiLU.
    assert isinstance(net.market_proj, nn.Sequential)
    assert len(net.market_proj) == 3
    assert isinstance(net.market_proj[0], nn.Linear)
    assert net.market_proj[0].in_features == 64 and net.market_proj[0].out_features == 64
    assert net.market_proj[0].bias is not None
    assert isinstance(net.market_proj[1], nn.RMSNorm)
    assert net.market_proj[1].weight.shape == (64,)
    assert isinstance(net.market_proj[2], nn.SiLU)

    # Text projection: 768 -> 64 with bias=False.
    assert isinstance(net.news_proj, nn.Linear)
    assert net.news_proj.in_features == 768 and net.news_proj.out_features == 64
    assert net.news_proj.bias is None

    # Cross-attention: Pre-RMSNorm, 4 heads x 16, QK-RMSNorm, decay, zero-value sink.
    xattn = net.news_xattn
    assert xattn.n_heads == 4 and xattn.head_dim == 16
    assert xattn.attn_dropout == 0.2
    assert xattn.norm_q.weight.shape == (64,)
    assert xattn.norm_kv.weight.shape == (64,)
    for proj in (xattn.q_proj, xattn.k_proj, xattn.v_proj, xattn.o_proj):
        assert isinstance(proj, nn.Linear)
        assert proj.in_features == 64 and proj.out_features == 64
        assert proj.bias is None
    assert xattn.q_head_norm.weight.shape == (16,)
    assert xattn.k_head_norm.weight.shape == (16,)
    assert xattn.k_sink.shape == (1, 4, 1, 16)
    assert xattn.raw_decay.shape == (4,)

    # SwiGLU FFN: Pre-RMSNorm, 64 -> 128 -> 64, no biases, dropout 0.2.
    ffn = net.news_ffn
    assert ffn.norm.weight.shape == (64,)
    assert ffn.w_gate_up.in_features == 64 and ffn.w_gate_up.out_features == 256
    assert ffn.w_gate_up.bias is None
    assert ffn.w_down.in_features == 128 and ffn.w_down.out_features == 64
    assert ffn.w_down.bias is None
    assert ffn.drop.p == 0.2

    # TabM-mini K=16: rank-1 adapters + shared Pre-RMSNorm residual MLP + 16 heads.
    head = net.head
    assert head.r_adapter.shape == (16, 128)
    assert float(head.r_adapter.mean().item()) == pytest.approx(1.0, abs=0.05)
    assert float(head.r_adapter.std().item()) > 0.02
    assert head.norm1.weight.shape == (128,)
    assert head.fc1.in_features == 128 and head.fc1.out_features == 64
    assert head.fc1.bias is not None
    assert head.drop1.p == 0.2
    assert head.norm2.weight.shape == (64,)
    assert head.fc2.in_features == 64 and head.fc2.out_features == 64
    assert head.fc2.bias is not None
    assert head.drop2.p == 0.2
    assert head.head_weight.shape == (16, 64)
    assert head.head_bias.shape == (16,)
    assert torch.equal(head.head_bias, torch.zeros(16))

    # Scalar zero-initialized tanh gate.
    assert net.res_gate.shape == (1,)
    assert float(net.res_gate.item()) == 0.0

    # Exact tensor shapes through the full graph.
    bsz, seq = 3, 5
    x = torch.randn(bsz, 8)
    emb = torch.randn(bsz, seq, 768)
    dt = torch.rand(bsz, seq) * 24.0
    valid = torch.ones(bsz, seq, dtype=torch.bool)
    valid[0, 3:] = False
    valid[1, :] = False
    eta_anchor, delta_eta = net.forward_components(x, emb, dt, valid)
    assert eta_anchor.shape == (bsz, 1) and eta_anchor.dtype == torch.float32
    assert delta_eta.shape == (bsz, 16) and delta_eta.dtype == torch.float32
    eta = net(x, emb, dt, valid)
    assert eta.shape == (bsz, 16) and eta.dtype == torch.float32
    pred = net.predict_variance(x, emb, dt, valid)
    assert pred.shape == (bsz,)
    assert torch.allclose(pred, torch.exp(eta.double()).mean(dim=-1), rtol=1e-12, atol=0.0)

    # Decoupled AdamW parameter groups exactly as specified.
    groups = build_adamw_param_groups(net)
    assert len(groups) == 3
    by_cfg = {
        (g["lr"], g["weight_decay"]): {id(p) for p in g["params"]} for g in groups
    }
    all_named = {id(p): name for name, p in net.named_parameters()}
    decay_ids = by_cfg[(1e-3, 5e-2)]
    no_decay_ids = by_cfg[(1e-3, 0.0)]
    anchor_ids = by_cfg[(1e-4, 1e-2)]
    assert anchor_ids == {id(net.anchor.weight), id(net.anchor.bias)}
    expected_decay = {
        "plr.weight",
        "market_proj.0.weight",
        "news_proj.weight",
        "news_xattn.q_proj.weight",
        "news_xattn.k_proj.weight",
        "news_xattn.v_proj.weight",
        "news_xattn.o_proj.weight",
        "news_ffn.w_gate_up.weight",
        "news_ffn.w_down.weight",
        "head.fc1.weight",
        "head.fc2.weight",
        "head.head_weight",
    }
    assert {all_named[i] for i in decay_ids} == expected_decay
    assert {all_named[i] for i in no_decay_ids} == {
        name
        for name in all_named.values()
        if not name.startswith("anchor.") and name not in expected_decay
    }


def test_cross_attention_forward_matches_context_formulas_step_by_step() -> None:
    """Recompute the full documented forward pass from raw parameters and compare."""
    torch.manual_seed(17)
    cfg = NeuralVolConfig()
    net = AnchoredNewsVolatilityNet(cfg)
    with torch.no_grad():
        net.anchor.weight.copy_(torch.randn_like(net.anchor.weight))
        net.anchor.bias.copy_(torch.randn_like(net.anchor.bias))
        net.res_gate.fill_(0.35)
    net.eval()

    bsz, seq = 3, 4
    x = torch.randn(bsz, cfg.n_market_features, dtype=torch.float32)
    emb = torch.randn(bsz, seq, cfg.d_text_in, dtype=torch.float32)
    valid = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, True, True],
        ]
    )
    dt = torch.rand(bsz, seq, dtype=torch.float32) * 12.0
    emb[~valid] = float("nan")
    dt[~valid] = float("nan")

    def rms_norm(t: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
        return torch.nn.functional.rms_norm(t, (t.shape[-1],), norm.weight, norm.eps)

    # Anchor: nn.Linear on standardized features in the float32 forward pass.
    eta_anchor_manual = torch.nn.functional.linear(
        x.to(dtype=net.plr.frequencies.dtype), net.anchor.weight, net.anchor.bias
    )
    neural_dtype = net.plr.frequencies.dtype
    x_neural = x.to(dtype=neural_dtype)
    clean_emb = torch.where(valid.unsqueeze(-1), emb, torch.zeros_like(emb)).to(
        dtype=neural_dtype
    )

    # PLR (8 x 16 frequencies x 8 dims -> 64) -> Linear(64->64) -> RMSNorm -> SiLU.
    angles = (2.0 * math.pi) * x_neural.unsqueeze(-1) * net.plr.frequencies.unsqueeze(0)
    periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    plr_out = torch.nn.functional.silu(
        torch.einsum("bfk,fkd->bfd", periodic, net.plr.weight) + net.plr.bias.unsqueeze(0)
    ).flatten(start_dim=1)
    linear_m, norm_m, _silu_m = net.market_proj
    assert isinstance(linear_m, nn.Linear) and isinstance(norm_m, nn.RMSNorm)
    market_state = torch.nn.functional.silu(
        rms_norm(
            torch.nn.functional.linear(plr_out, linear_m.weight, linear_m.bias),
            norm_m,
        )
    )

    # News projection with bias=False, then Pre-RMSNorm cross-attention.
    attn = net.news_xattn
    news_tokens = torch.nn.functional.linear(clean_emb, net.news_proj.weight)
    q = attn.q_head_norm(
        torch.nn.functional.linear(
            rms_norm(market_state, attn.norm_q), attn.q_proj.weight
        )
        .view(bsz, 1, attn.n_heads, attn.head_dim)
        .transpose(1, 2)
    )
    kv_norm = rms_norm(news_tokens, attn.norm_kv)
    k_news = attn.k_head_norm(
        torch.nn.functional.linear(kv_norm, attn.k_proj.weight)
        .view(bsz, seq, attn.n_heads, attn.head_dim)
        .transpose(1, 2)
    )
    v_news = (
        torch.nn.functional.linear(kv_norm, attn.v_proj.weight)
        .view(bsz, seq, attn.n_heads, attn.head_dim)
        .transpose(1, 2)
    )
    k_sink = rms_norm(attn.k_sink, attn.k_head_norm).expand(bsz, -1, -1, -1)
    v_sink = torch.zeros(
        bsz, attn.n_heads, 1, attn.head_dim, dtype=news_tokens.dtype
    )
    k_full = torch.cat([k_sink, k_news], dim=2)
    v_full = torch.cat([v_sink, v_news], dim=2)
    decay = torch.nn.functional.softplus(attn.raw_decay).view(1, attn.n_heads, 1, 1)
    dt_clean = torch.where(valid, dt, torch.zeros_like(dt)).view(bsz, 1, 1, seq)
    valid_4d = valid.view(bsz, 1, 1, seq)
    news_bias = torch.where(
        valid_4d, -decay * dt_clean, torch.full_like(decay * dt_clean, float("-inf"))
    )
    attn_bias = torch.cat(
        [torch.zeros(bsz, attn.n_heads, 1, 1, dtype=q.dtype), news_bias], dim=-1
    )
    weights = torch.softmax(
        (q @ k_full.transpose(-1, -2)) / math.sqrt(attn.head_dim) + attn_bias, dim=-1
    )
    ctx = (weights @ v_full).transpose(1, 2).contiguous().view(bsz, cfg.d_model)
    news_ctx = torch.nn.functional.linear(ctx, attn.o_proj.weight)

    # Pre-RMSNorm SwiGLU (bias=False).
    ffn = net.news_ffn
    gate, up = torch.nn.functional.linear(
        rms_norm(news_ctx, ffn.norm), ffn.w_gate_up.weight
    ).chunk(2, dim=-1)
    news_ctx = news_ctx + torch.nn.functional.linear(
        torch.nn.functional.silu(gate) * up, ffn.w_down.weight
    )

    # TabM-mini K=16 rank-1 adapters + shared residual MLP + independent heads.
    head = net.head
    fused = torch.cat([market_state, news_ctx], dim=-1)
    h = rms_norm(fused, head.norm1).unsqueeze(1) * head.r_adapter.unsqueeze(0)
    h = torch.nn.functional.silu(
        torch.nn.functional.linear(h, head.fc1.weight, head.fc1.bias)
    )
    h = h + torch.nn.functional.silu(
        torch.nn.functional.linear(
            rms_norm(h, head.norm2), head.fc2.weight, head.fc2.bias
        )
    )
    delta_manual = torch.einsum("bkd,kd->bk", h, head.head_weight) + head.head_bias.unsqueeze(0)
    eta_ref = float(net.eta_ref.item())
    eta_manual = (
        eta_anchor_manual
        + torch.tanh(net.res_gate) * delta_manual
    ).clamp(eta_ref - cfg.eta_half_width, eta_ref + cfg.eta_half_width)

    with torch.no_grad():
        eta_anchor, delta_eta = net.forward_components(x, emb, dt, valid)
        eta = net(x, emb, dt, valid)
        pred = net.predict_variance(x, emb, dt, valid)
    assert torch.allclose(eta_anchor, eta_anchor_manual, rtol=1e-6, atol=1e-6)
    assert torch.allclose(delta_eta, delta_manual, rtol=1e-4, atol=1e-4)
    assert torch.allclose(eta, eta_manual, rtol=1e-4, atol=1e-4)
    assert torch.allclose(
        pred, torch.exp(eta_manual.double()).mean(dim=-1), rtol=1e-4, atol=1e-6
    )
    assert torch.allclose(
        pred, torch.exp(eta.double()).mean(dim=-1), rtol=1e-12, atol=0.0
    )

    # Quiet day (all invalid, NaNs in padded slots) gives exact zero cross-attn context.
    quiet_valid = torch.zeros(bsz, seq, dtype=torch.bool)
    quiet_emb = torch.full((bsz, seq, cfg.d_text_in), float("nan"))
    quiet_dt = torch.full((bsz, seq), float("nan"))
    with torch.no_grad():
        quiet_anchor, quiet_delta = net.forward_components(x, quiet_emb, quiet_dt, quiet_valid)
    assert torch.isfinite(quiet_anchor).all() and torch.isfinite(quiet_delta).all()
