"""1:1 theory verification: exact model-contract numbers and model invariants."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from vol_core.math_exact import MU_4_3, THETA_BNS, bns_decompose
from vol_core.qlike import patton_qlike
from vol_features.news_features import article_text
from vol_models.exact_glm import (
    ConvexQlikeSpec,
    FoldStandardizer,
    gamma_qlike_objective_and_gradient,
)

from tests.helpers import seed_torch

# ---------------------------------------------------------------------------
# Brick 1: BNS / RV exactness
# ---------------------------------------------------------------------------


def test_exact_bns_constants() -> None:
    assert math.isclose(MU_4_3, 0.83086, abs_tol=5e-5)
    expected_theta = (math.pi / 2.0) ** 2 + math.pi - 5.0
    assert math.isclose(THETA_BNS, expected_theta, rel_tol=1e-15)
    # The prose approximation 0.60899 is rounded; the exact expression is authoritative.
    assert math.isclose(THETA_BNS, 0.608993753862133, abs_tol=1e-12)
    expected_mu = (2.0 ** (2.0 / 3.0)) * math.gamma(7.0 / 6.0) / math.gamma(0.5)
    assert math.isclose(MU_4_3, expected_mu, rel_tol=1e-15)


def test_bns_toy_trace_calm_vs_jump() -> None:
    # 10 calm bars with |return| = 0.001 (alternating signs) then inject +0.010 on bar index 5.
    calm = np.array([0.001, -0.001, 0.001, -0.001, 0.001, -0.001, 0.001, -0.001, 0.001, -0.001])
    rv_calm = float(np.sum(calm**2))
    assert math.isclose(rv_calm, 1e-5, rel_tol=1e-12)
    jump = calm.copy()
    jump[5] = 0.010
    rv_jump = float(np.sum(jump**2))
    assert math.isclose(rv_jump, 0.000109, rel_tol=1e-12)
    # RV exploded 10.9x
    assert math.isclose(rv_jump / rv_calm, 10.9, rel_tol=1e-12)

    dec_calm = bns_decompose(calm, alpha=0.01)
    assert math.isclose(dec_calm.rv, rv_calm, rel_tol=1e-15)
    assert dec_calm.jump == 0.0
    assert dec_calm.continuous == dec_calm.rv

    dec_jump_01 = bns_decompose(jump, alpha=0.01)
    dec_jump = bns_decompose(jump, alpha=0.05)
    assert math.isclose(dec_jump.rv, rv_jump, rel_tol=1e-15)
    # Exact finite-sample BV formula
    m = len(jump)
    abs_r = np.abs(jump)
    bv_expected = (math.pi / 2.0) * (m / (m - 1.0)) * float(np.dot(abs_r[1:], abs_r[:-1]))
    assert math.isclose(dec_jump.bv, bv_expected, rel_tol=1e-15)
    # Jump day is detected: C + J == RV, J >= 0, C > 0, and j is max(RV-BV,0).
    assert math.isclose(dec_jump.continuous + dec_jump.jump, dec_jump.rv, rel_tol=0, abs_tol=1e-18)
    # With only 10 bars and 1% significance the BNS statistic is just below the 2.326 cutoff
    # (2.3003); at 5% (1.645) the toy jump is extracted. This verifies threshold sensitivity.
    assert dec_jump_01.z_stat > 1.645 and dec_jump_01.z_stat < 2.326347874
    assert dec_jump_01.jump == 0.0
    assert dec_jump.z_stat > 1.6448536
    assert dec_jump.jump > 0.0
    assert math.isclose(dec_jump.jump, max(dec_jump.rv - dec_jump.bv, 0.0), rel_tol=1e-15)
    assert dec_jump.continuous > 0.0
    # BV moves roughly ~3x on this toy vs RV 10.9x (per spec trace, rough magnitude)
    assert dec_jump.bv / dec_calm.bv < 5.0
    assert dec_jump.bv / dec_calm.bv > 1.55


def test_bns_exact_decomposition_and_scale_invariance() -> None:
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0, 0.004, size=78)
    dec = bns_decompose(returns)
    assert dec.continuous + dec.jump == pytest.approx(dec.rv, rel=0, abs=1e-18)
    assert dec.continuous >= 0.0 and dec.jump >= 0.0
    # Positive scaling of prices leaves log returns unchanged (simulate exact ratio construction)
    prices = 100.0 * np.exp(np.cumsum(returns))
    lam = 0.37
    ret_scaled = np.diff(np.log(lam * prices / (lam * prices[0])))
    ret_scaled = np.concatenate([[np.log(lam * prices[0] / (lam * 100.0))], ret_scaled])
    dec_scaled = bns_decompose(ret_scaled)
    assert dec_scaled.rv == pytest.approx(dec.rv, rel=1e-12)
    assert dec_scaled.bv == pytest.approx(dec.bv, rel=1e-12)
    assert dec_scaled.continuous == pytest.approx(dec.continuous, rel=1e-12)
    assert dec_scaled.jump == pytest.approx(dec.jump, rel=1e-12)


def test_bns_edge_and_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        bns_decompose(np.array([0.001, 0.002]))
    with pytest.raises(ValueError):
        bns_decompose(np.array([0.001, np.nan, 0.002]))
    with pytest.raises(ValueError):
        bns_decompose(np.array([0.001, 0.002, 0.003]), alpha=1.5)
    zeros = bns_decompose(np.zeros(78))
    assert zeros.rv == 0.0 and zeros.jump == 0.0 and zeros.continuous == 0.0
    one_jump_zero_neighbors = np.zeros(10)
    one_jump_zero_neighbors[5] = 0.01
    dec = bns_decompose(one_jump_zero_neighbors)
    # Degenerate BV=0 sample has no testable jump split; C+J == RV is preserved.
    assert dec.continuous == dec.rv and dec.jump == 0.0 and dec.z_stat == 0.0


def test_price_scaling_group_symmetry_and_additive_breakage() -> None:
    rng = np.random.default_rng(4)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=78)))
    lam = 7.3
    r_mul = np.diff(np.log(prices))
    r_scaled = np.diff(np.log(lam * prices))
    assert np.allclose(r_mul, r_scaled, rtol=1e-13, atol=1e-15)
    # Additive adjustment (subtracting a $2 dividend) breaks ratio invariance.
    r_add = np.diff(np.log(prices - 2.0))
    r_add_scaled = np.diff(np.log(lam * prices - 2.0))
    assert not np.allclose(r_add, r_add_scaled, rtol=1e-6, atol=1e-8)
    # A 2% dividend on price ~100 creates a large fake return on the first bar.
    rv_adj_mul = float(np.sum(np.diff(np.log(0.98 * prices)) ** 2))
    rv_adj_add = float(np.sum(np.diff(np.log(prices - 2.0)) ** 2))
    assert rv_adj_mul == pytest.approx(float(np.sum(r_mul**2)), rel=1e-12)
    # Subtracting $2 on a ~$100 price path injects a ~4.1% RV distortion (matching the
    # +4.10% Garman-Klass/additive-adjustment figure in the design notes).
    rel_distortion = (rv_adj_add - rv_adj_mul) / rv_adj_mul
    assert rel_distortion > 0.03
    assert rel_distortion == pytest.approx(0.041, abs=0.01)


# ---------------------------------------------------------------------------
# Brick 2: QLIKE Gamma-GLM exact properties
# ---------------------------------------------------------------------------


def test_jensen_bias_worked_numbers() -> None:
    mu = math.log(1e-4)
    s = 0.65
    h_naive = math.exp(mu)
    h_star = math.exp(mu + 0.5 * s * s)
    assert h_naive == pytest.approx(0.0001, rel=1e-12)
    assert h_star == pytest.approx(0.0001235, rel=1e-3)  # prose rounds to 0.000124 (17.64% vol)
    assert math.isclose(h_star / h_naive, math.exp(0.5 * s * s), rel_tol=1e-12)
    assert math.isclose(h_star / h_naive, 1.2352, abs_tol=5e-4)  # 23.5% higher expected variance
    expected_qlike_star = 0.5 * s * s
    qlike_naive = math.exp(0.5 * s * s) - 1.0
    assert expected_qlike_star == pytest.approx(0.21125, abs=1e-12)
    assert qlike_naive == pytest.approx(0.23522, abs=1e-4)
    assert math.isclose(qlike_naive / expected_qlike_star, 1.113466, abs_tol=1e-4)
    # Monte Carlo check with Student-t(7) noise scaled to residual std 0.65
    rng = np.random.default_rng(1)
    t_draws = rng.standard_t(df=7, size=400_000)
    t_draws = t_draws / math.sqrt(7.0 / 5.0)  # unit variance
    log_y = mu + s * t_draws
    y = np.exp(log_y)
    q_star = float(np.mean(patton_qlike(y, np.full_like(y, h_star))))
    q_naive = float(np.mean(patton_qlike(y, np.full_like(y, h_naive))))
    assert q_naive > q_star * 1.05


def test_glm_exact_gradient_and_scale_equivariance() -> None:
    rng = np.random.default_rng(7)
    n, p = 250, 4
    x = rng.normal(size=(n, p))
    eta_true = -9.0 + 0.25 * x[:, 0] - 0.15 * x[:, 1]
    y = np.exp(eta_true + rng.normal(scale=0.35, size=n))
    spec = ConvexQlikeSpec()
    fit = spec.fit(x, y)
    pred = fit.predict(x)
    assert np.all(np.isfinite(fit.beta))
    assert np.all(pred > 0)
    q_base = patton_qlike(y, pred)

    # Production unclipped convex QMLE objective/gradient: finite differences must
    # match the exact gradient returned by the SAME function used by the optimizer.
    xs = FoldStandardizer.fit(x).transform(x)
    design = np.column_stack([np.ones(n), xs])
    lam = spec.l2_penalty
    assert math.isclose(lam, 1e-2, rel_tol=0.0, abs_tol=1e-15)
    beta_test = fit.beta + rng.normal(scale=0.05, size=fit.beta.size)
    _, analytic = gamma_qlike_objective_and_gradient(beta_test, design, y, l2_penalty=lam)
    eps = 1e-6
    fd = np.array(
        [
            (
                gamma_qlike_objective_and_gradient(beta_test + eps * e, design, y, l2_penalty=lam)[
                    0
                ]
                - gamma_qlike_objective_and_gradient(
                    beta_test - eps * e, design, y, l2_penalty=lam
                )[0]
            )
            / (2 * eps)
            for e in np.eye(beta_test.size)
        ]
    )
    assert np.allclose(fd, analytic, rtol=1e-5, atol=1e-7)

    # Strict convexity: Hessian = (1/n) X' diag(y*exp(-Xb)) X + lam*diag(0,1,...,1)
    # is positive definite for strictly positive y, full-rank X and lam > 0.
    raw_eta = design @ beta_test
    hess = (design.T * (y * np.exp(-raw_eta))) @ design / n
    reg = np.eye(design.shape[1])
    reg[0, 0] = 0.0
    hess = hess + lam * reg
    eigvals = np.linalg.eigvalsh(hess)
    assert float(eigvals[0]) > 0.0
    # At the BFGS optimum the unclipped gradient vanishes; clipping is prediction-only.
    _, grad_fit = gamma_qlike_objective_and_gradient(fit.beta, design, y, l2_penalty=lam)
    assert float(np.max(np.abs(grad_fit))) < 1e-5
    assert np.all(fit.predict_eta(x) >= fit.eta_ref - fit.eta_half_width)
    assert np.all(fit.predict_eta(x) <= fit.eta_ref + fit.eta_half_width)

    # Scale equivariance across daily/annualized/percent targets
    for c in (0.37, 252.0, 1e4, 1e6):
        fit_c = spec.fit(x, c * y)
        pred_c = fit_c.predict(x)
        q_c = patton_qlike(c * y, pred_c)
        assert np.allclose(pred_c, c * pred, rtol=1e-5, atol=1e-15)
        assert np.allclose(q_c, q_base, rtol=1e-5, atol=1e-8)
        # Loss ranking is preserved wherever neighbours are separated beyond
        # optimizer tolerance; near-ties may legitimately swap across fits.
        order = np.argsort(q_base)
        separated = np.diff(q_base[order]) > 1e-3 * q_base[order][1:]
        assert separated.any() and np.all(np.diff(q_c[order])[separated] > 0.0)
        assert fit_c.eta_ref == pytest.approx(fit.eta_ref + math.log(c), rel=1e-12)
        assert fit_c.beta[0] == pytest.approx(fit.beta[0] + math.log(c), abs=1e-3)
        assert np.allclose(fit_c.beta[1:], fit.beta[1:], atol=5e-3)
    # Relative clipping bounds shift with eta_ref, never absolute hard-coded values
    assert fit.eta_ref == pytest.approx(math.log(float(np.mean(y))), rel=1e-15)


def test_fold_standardizer_properties() -> None:
    x = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [100.0, 5.0], [2.0, 5.0]])
    std = FoldStandardizer.fit(x, winsor_q=(0.0, 1.0))
    xs = std.transform(x)
    assert np.allclose(xs[:, 0].mean(), 0.0, atol=1e-12)
    assert std.scale[1] == 1.0
    assert np.all(xs[:, 1] == 0.0)
    # Winsorization clips extreme 100 before standardizing
    std_w = FoldStandardizer.fit(x, winsor_q=(0.2, 0.8))
    xw = std_w.transform(x)
    assert xw[3, 0] <= (np.max(xw[:, 0]) + 1e-12)
    with pytest.raises(ValueError):
        std.transform(np.ones((1, 3)))


def test_article_text_contract() -> None:
    assert article_text("Headline", "Summary") == "Headline. Summary"
    assert article_text("Headline.", "Summary") == "Headline. Summary"
    assert article_text("Headline", None) == "Headline"


# ---------------------------------------------------------------------------
# Exact AnchoredNewsVolatilityNet architecture invariants
# ---------------------------------------------------------------------------

import torch  # noqa: E402
from vol_models.neural.anchored import (  # noqa: E402
    AnchoredNewsVolatilityNet,
    NeuralVolConfig,
    patton_qlike_member_loss,
)
from vol_models.neural.layers import (  # noqa: E402
    ContinuousTimeNewsCrossAttention,
    PeriodicNumericalEmbedding,
    SwiGLUBlock,
)
from vol_models.neural.training import build_adamw_param_groups  # noqa: E402


def _toy_glm_and_data(
    *, d_text: int = 8
) -> tuple[Any, np.ndarray, np.ndarray, Any, NeuralVolConfig]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 8))
    y = np.exp(-9.0 + 0.2 * x[:, 0] - 0.1 * x[:, 1] + rng.normal(0.0, 0.1, size=60))
    glm = ConvexQlikeSpec("test").fit(x[:44], y[:44])
    cfg = NeuralVolConfig(
        n_market_features=8,
        d_text_in=d_text,
        d_model=8,
        n_heads=2,
        n_plr_freqs=2,
        d_plr_embed=2,
        k_ensemble=4,
        dropout=0.0,
    )
    return rng, x, y, glm, cfg


def test_plr_embedding_shape_and_frequencies() -> None:
    seed_torch(0)
    plr = PeriodicNumericalEmbedding(n_features=3, n_frequencies=5, d_embedding=4)
    x = torch.randn(7, 3)
    out = plr(x)
    assert out.shape == (7, 12)
    assert torch.isfinite(out).all()
    assert plr.frequencies.shape == (3, 5)
    assert not torch.allclose(plr(x), plr(x + 0.5))


def test_pre_rmsnorm_swiglu_preserves_exact_zero() -> None:
    seed_torch(0)
    block = SwiGLUBlock(16, hidden_mult=2.0, dropout=0.0)
    zero = torch.zeros(4, 16, requires_grad=True)
    out = block(zero)
    assert torch.equal(out, torch.zeros(4, 16))
    out.sum().backward()
    assert zero.grad is not None and torch.isfinite(zero.grad).all()
    assert block.w_gate_up.bias is None and block.w_down.bias is None


def test_cross_attention_quiet_day_exact_zero_and_sink() -> None:
    seed_torch(0)
    attn = ContinuousTimeNewsCrossAttention(16, n_heads=4, attn_dropout=0.0)
    market = torch.randn(3, 16)
    news = torch.zeros(3, 5, 16)
    dt = torch.rand(3, 5) * 10
    valid = torch.zeros(3, 5, dtype=torch.bool)
    out = attn(market, news, dt, valid)
    assert torch.equal(out, torch.zeros_like(out))
    swiglu = SwiGLUBlock(16, dropout=0.0)
    assert torch.equal(swiglu(out), torch.zeros_like(out))
    assert attn.v_proj.bias is None and attn.o_proj.bias is None
    assert attn.q_proj.bias is None and attn.k_proj.bias is None


def test_attention_decay_init_multi_scale_half_lives() -> None:
    attn = ContinuousTimeNewsCrossAttention(64, n_heads=4, attn_dropout=0.0, half_lives=(1.0, 48.0))
    decay_per_hour = torch.nn.functional.softplus(attn.raw_decay).detach().numpy()
    half_lives = math.log(2.0) / decay_per_hour
    assert half_lives[0] == pytest.approx(1.0, rel=1e-5)
    assert half_lives[-1] == pytest.approx(48.0, rel=1e-5)
    assert np.all(np.diff(half_lives) > 0)


def test_nan_padded_news_sanitized_before_projection_and_backward() -> None:
    _rng, x, _y, glm, cfg = _toy_glm_and_data(d_text=12)
    seed_torch(5)
    net = AnchoredNewsVolatilityNet(cfg, eta_ref=glm.eta_ref)
    net.load_anchor_from_glm(glm)
    b, seq = 6, 4
    xs = torch.as_tensor(glm.standardizer.transform(x[:b]), dtype=torch.float32)
    emb = torch.randn(b, seq, cfg.d_text_in)
    dt = torch.rand(b, seq) * 6.0
    valid = torch.tensor(
        [
            [True, False, False, False],
            [False, False, False, False],
            [True, True, True, True],
            [True, False, False, False],
            [True, True, False, False],
            [False, False, False, False],
        ]
    )
    emb[~valid] = float("nan")
    dt[~valid] = float("nan")
    emb.requires_grad_(True)
    net.train()
    out = net(xs, emb, dt, valid)
    assert torch.isfinite(out).all()
    out.pow(2).mean().backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    assert torch.equal(emb.grad[~valid], torch.zeros_like(emb.grad[~valid]))
    for p in net.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_step0_anchor_parity_exact_tanh_gate_and_step0_gradient() -> None:
    _rng, x, y, glm, cfg = _toy_glm_and_data()
    seed_torch(101)
    net = AnchoredNewsVolatilityNet(cfg, eta_ref=glm.eta_ref)
    net.load_anchor_from_glm(glm)
    assert float(net.res_gate.item()) == 0.0
    b, seq = 8, 3
    xs = torch.as_tensor(glm.standardizer.transform(x[:b]), dtype=torch.float32)
    emb = torch.randn(b, seq, cfg.d_text_in)
    dt = torch.rand(b, seq) * 5.0
    valid = torch.ones(b, seq, dtype=torch.bool)
    valid[:, 2] = False
    net.eval()
    with torch.inference_mode():
        eta_members = net(xs, emb, dt, valid)
        h = net.predict_variance(xs, emb, dt, valid)
        h_glm = glm.predict(x[:b])
    eta_anchor = net.anchor(xs)
    assert torch.allclose(eta_members, eta_anchor.expand_as(eta_members), rtol=0, atol=0)
    assert np.allclose(h.numpy(), h_glm, rtol=1e-5, atol=1e-10)
    net.train()
    opt = torch.optim.AdamW(build_adamw_param_groups(net))
    seed_torch(3)
    loss0 = patton_qlike_member_loss(
        net(xs, emb, dt, valid), torch.as_tensor(y[:b], dtype=torch.float64)
    )
    loss0.backward()  # pyright: ignore[reportUnknownMemberType]
    assert net.res_gate.grad is not None
    assert abs(float(net.res_gate.grad.item())) > 1e-12
    assert net.news_proj.weight.grad is not None
    assert float(net.news_proj.weight.grad.abs().max().item()) == 0.0
    opt.step()  # pyright: ignore[reportUnknownMemberType]
    assert float(net.res_gate.item()) != 0.0
    opt.zero_grad(set_to_none=True)
    patton_qlike_member_loss(
        net(xs, emb, dt, valid), torch.as_tensor(y[:b], dtype=torch.float64)
    ).backward()  # pyright: ignore[reportUnknownMemberType]
    assert float(net.news_proj.weight.grad.abs().max().item()) > 0.0


def test_tabm_mini_structure_adamw_groups_and_variance_mean() -> None:
    _rng, x, _y, glm, cfg = _toy_glm_and_data()
    seed_torch(1)
    net = AnchoredNewsVolatilityNet(cfg, eta_ref=glm.eta_ref)
    net.load_anchor_from_glm(glm)
    r = net.head.r_adapter.detach().numpy()
    assert r.shape == (cfg.k_ensemble, 2 * cfg.d_model)
    assert abs(float(r.mean()) - 1.0) < 0.05
    assert 0.05 < float(r.std()) < 0.15
    assert net.head.head_weight.shape == (cfg.k_ensemble, cfg.d_model)
    groups = build_adamw_param_groups(net)
    assert len(groups) == 3
    anchor_decay = [g for g in groups if g["lr"] == 1e-4 and g["weight_decay"] == 1e-2]
    assert len(anchor_decay) == 1
    assert {id(p) for p in anchor_decay[0]["params"]} == {
        id(net.anchor.weight),
        id(net.anchor.bias),
    }
    with torch.no_grad():
        net.res_gate.fill_(0.7)
    xs = torch.as_tensor(glm.standardizer.transform(x[:5]), dtype=torch.float32)
    emb = torch.randn(5, 2, cfg.d_text_in)
    valid = torch.ones(5, 2, dtype=torch.bool)
    net.eval()
    with torch.inference_mode():
        eta_k = net(xs, emb, torch.ones(5, 2), valid)
        pred = net.predict_variance(xs, emb, torch.ones(5, 2), valid)
    assert pred.numpy() == pytest.approx(torch.exp(eta_k.double()).mean(dim=-1).numpy(), rel=1e-12)


def test_quiet_day_network_default_gate_matches_anchor() -> None:
    _rng, x, _y, glm, cfg = _toy_glm_and_data()
    seed_torch(4)
    net = AnchoredNewsVolatilityNet(cfg, eta_ref=glm.eta_ref)
    net.load_anchor_from_glm(glm)
    net.eval()
    xs = torch.as_tensor(glm.standardizer.transform(x[:4]), dtype=torch.float32)
    valid = torch.ones(4, 3, dtype=torch.bool)
    dt = torch.ones(4, 3)
    with torch.inference_mode():
        a = net.predict_variance(xs, torch.randn(4, 3, cfg.d_text_in), dt, valid)
        b = net.predict_variance(xs, torch.zeros(4, 3, cfg.d_text_in), dt, valid)
    assert torch.allclose(a, b, rtol=0, atol=0)
    assert np.allclose(a.numpy(), glm.predict(x[:4]), rtol=1e-5, atol=1e-10)
