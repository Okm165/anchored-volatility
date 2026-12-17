# Anchored Volatility

[![CI](https://github.com/Okm165/anchored-volatility/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Okm165/anchored-volatility/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![Packaging: uv](https://img.shields.io/badge/packaging-uv-DE5FE9)](https://docs.astral.sh/uv/)

**Point-in-time cross-attention volatility modeling for VTI next-session realized variance.**

`anchored-volatility` is a leakage-controlled research pipeline for predicting
VTI's next-session regular-session 5-minute realized variance. It combines
lagged realized-volatility state, lagged CBOE implied-volatility surfaces, and
strictly pre-cutoff news text around a single final model:
[`AnchoredNewsVolatilityNet`](packages/vol-models/src/vol_models/neural/anchored.py).

> **Research outcome.** The final model is an honest falsification study: it
> did not deliver a validated improvement over its fold-local convex QLIKE
> anchor. See [Results](#results) and [`RESULTS.md`](RESULTS.md) for the full
> evidence.

## Contents

- [Overview](#overview)
- [Final model](#final-model--anchorednewsvolatilitynet)
- [Evaluation geometry and leakage controls](#evaluation-geometry-and-leakage-controls)
- [Results](#results)
- [Quickstart](#quickstart)
- [Repository layout](#repository-layout)
- [Verification](#verification)
- [Generated outputs](#generated-outputs)

## Overview

The pipeline predicts regular-session 5-minute realized variance of VTI on XNYS
session `t` using only information available at **09:25:00 America/New_York**:

1. **Past realized volatility** — VTI regular-session 5-minute bars through
   session `t-1` close, decomposed via BNS `RV = C + J`, then folded through
   exact 4-tuple normalized exponential-decay monoid kernels (`h_f = 3d`,
   `h_s = 22d`) into exponential path memories and Studentized leverage `z_f`,
   `z_s`.
2. **Current implied volatility** — CBOE daily closes strictly lagged to session
   `t-1`: `ln(VIX_{t-1}^2 / 252)` and `ln(VIX3M_{t-1} / VIX_{t-1})`. `VVIX` and
   `SKEW` are retained as diagnostic surface fields.
3. **Point-in-time text** — raw Alpaca News firehose with
   **`created_at_utc < 09:25:00 America/New_York`** on session `t`, embedded by
   the frozen `ChronoBERT` checkpoint `min(Y-1, 2024)`.

The target is `y_rv = RV_t`, the upcoming regular-session realized variance after
the cutoff. Incomplete and half-day sessions are excluded from targets and model
eligibility. The fold-local convex GLM provides the `anchor` baseline; the full model is
reported as `net`.

## Final model — `AnchoredNewsVolatilityNet`

Implementation:
[`packages/vol-models/src/vol_models/neural/`](packages/vol-models/src/vol_models/neural)
(`anchored.py`, `layers.py`, `training.py`, `training_data.py`).
The architecture and training contract are pinned by
[`tests/test_context_alignment.py`](tests/test_context_alignment.py).

- **Market path:** 8 `MARKET_FEATURES` (`ln_c_f`, `ln_c_s`, `ln_j_f`, `z_f`, `z_s`,
  `ln_vix_var`, `vix_term_slope`, `ln_gap_days`) -> fold-local Winsor
  `(0.5%, 99.5%)` + z-score -> PLR `(8 features × 16 frequencies × 8 dims -> 64)`
  -> `Linear(64->64) -> RMSNorm(64) -> SiLU` -> 64-d `market_state` query.
- **Text path:** up to 64 **most recent** strictly pre-cutoff articles within 24h
  (`dt_hours = (tau_t - created_at_utc)/3600`, text = `headline + summary`,
  oldest->newest), frozen per-fold `ChronoBERT` (`min(Y-1, 2024)`) masked-mean
  L2-normalized 768-d embeddings, pre-projection NaN sanitizer,
  `Linear(768->64, bias=False)`.
- **Continuous-time cross-attention:** 4 heads, `head_dim=16`, Pre-RMSNorm,
  per-head QK-RMSNorm, projections `bias=False`, learned null key `k_sink` paired
  with an exact zero-value sink, per-head decay bias `-softplus(raw_decay_h)*dt_h`
  initialized over 1–48h half-lives, exact SDPA (ROCm `SDPBACKEND.MATH` guard).
  Quiet days produce exact zero context with no NaN.
- **SwiGLU FFN:** Pre-RMSNorm residual block, `hidden_mult=2.0`
  (`64 -> 128 -> 64`), `bias=False`, dropout `0.2`; exact zero stays zero.
- **TabM-mini implicit ensemble (`K=16`):** concatenate `[market_state, news_ctx]`
  -> `(B,128)`; rank-1 adapters `N(1.0, 0.1^2)`; shared Pre-RMSNorm residual MLP
  `128->64->64`; 16 independent scalar heads `delta_eta`. Training loss is the
  average of the 16 individual Patton QLIKE losses in float64; inference combines
  members by arithmetic mean in variance space `mean_k exp(eta_k)`.
- **Anchor + gate:** fold-local convex QLIKE Gamma-GLM on inner train only
  (`glm_l2=1e-2`, `eta_ref ± 8`), warm-starting a plain float32
  `nn.Linear(8->1)` anchor; forward pass in float32, QLIKE loss and
  variance-space aggregation in float64; zero-initialized scalar `gamma`;
  `eta = clip(eta_anchor + tanh(gamma) * delta_eta, eta_ref ± 8)`.
  Step-0 members equal the linear anchor exactly and `d eta/d gamma = delta_eta
  != 0` wakes the branch on step 1 (parity vs BFGS GLM checked at
  `rtol=1e-5, atol=1e-10`).
- **Training recipe:** `AdamW`, `lr_neural=1e-3`, `lr_anchor=1e-4`,
  `weight_decay=5e-2` on 2D+ neural matrices, anchor group `wd=1e-2` on both
  anchor weight and bias, zero decay on norms/biases/scalars/`raw_decay`/
  `res_gate`/`k_sink`/`r_adapter`/PLR `frequencies`; `grad_clip=1.0`, cosine
  schedule, full inner-train batch, `max_epochs=80`, `patience=15`, seeds
  `(11,22,33,44,55)` with deterministic seeding. Early stopping tracks mean
  inner-validation QLIKE and restores best state (including step 0). Parameter
  count: **112,574 / seed**, **562,870 / 5-seed fold**.

## Evaluation geometry and leakage controls

- Data scope `2021-01-01+` only; decision cutoff 09:25:00 ET on XNYS sessions.
- Rolling geometry: `W=700`, refit `S=21`, inner embargo `22`, inner validation
  `200`, `min_train=252`, inner train `478`; dev `2023-10-01..2024-12-31`,
  untouched lockbox `2025-01-01..2026-12-31`; 39 folds (15 dev / 24 lockbox),
  296 dev + 486 lockbox OOF rows.
- Fold-specific ChronoBERT checkpoint `min(Y-1, 2024)`; checkpoint-isolated
  checksummed text cache; bit-exact causal prefix-invariance proof; fold-isolation
  audits; no lockbox tuning.

## Results

Only the final cross-attention model was trained: **39 folds × 5 seeds = 195
fits** using the literal most-recent-64 causal text windows (1,495 sessions, all
64 articles, max article age 16.88h).

| Split | n | Anchor | Full | No-news | Permuted | Full-anchor DM p | Full-no_news p | Full-permuted p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev | 296 | 0.190650 | 0.192127 | 0.191395 | 0.191826 | 0.0245 | 0.0756 | 0.0864 |
| Lockbox | 486 | 0.287876 | 0.287943 | 0.285147 | 0.288076 | 0.9822 | 0.1454 | 0.9052 |

The model does not deliver a validated win: dev worsens the anchor
(delta `+0.001478`, DM p `0.0245`), the text branch is worse than zero-news on
both splits (dev delta `+0.000732`, p `0.0756`; lockbox delta `+0.002796`,
p `0.1454`), and real news is statistically indistinguishable from date-permuted
news (dev p `0.0864`; lockbox p `0.9052`).

### Long-horizon training diagnostic

All 39 folds × 5 seeds were also trained for 200 continuous epochs without early
stopping:

- Median train QLIKE falls from `~0.143/0.151` (dev/lockbox epoch 1) to
  `~0.023/0.018` (epoch 200), while median test QLIKE rises to `~0.334/0.315`
  (`~1.75×/1.41×` the anchor) and median validation QLIKE rises to
  `~0.264/0.341`.
- Median `|tanh(gate)|` grows monotonically from `0.0010` to `~0.071`
  (range `0.056–0.080`) and never self-limits; TabM member std remains active
  (`~0.065/0.067`).
- Median best validation epoch is `18` (dev) / `28` (lockbox); at epoch 200 only
  `13.3%/17.5%` of seeds have test QLIKE below their fold anchor. Long training
  is strictly harmful; exact early stopping prevents catastrophic loss but still
  leaves mostly non-generalizing predictions.

See [`RESULTS.md`](RESULTS.md) for the compact results summary.

## Quickstart

### Requirements

- Python `3.12`
- [`uv`](https://docs.astral.sh/uv/)
- Alpaca API credentials for live ingestion (`--source live`), configured via
  `.env` from [`.env.example`](.env.example)

### Setup

```bash
# Install the workspace (CPU PyTorch example)
uv sync --extra cpu

# Optional accelerator extras: rocm or cu128
# uv sync --extra cu128

cp .env.example .env
# Fill in APCA_API_KEY_ID and APCA_API_SECRET_KEY for live ingestion
```

### Pipeline

```bash
# Stages 1/2: silver QA -> causal panel -> pre-model/causality audit
.venv/bin/anchored-vol --root ./run_market prepare

# Stages 3/4: rolling walk-forward -> verdict/artifacts
.venv/bin/anchored-vol --root ./run_market train
```

### Standalone exact-model experiments

```bash
# Final cross-attention model only, 39 folds x 5 seeds
.venv/bin/python scripts/build_recent64_news_windows.py
.venv/bin/python scripts/preencode_recent64_cache.py
.venv/bin/python scripts/train_cross_attention_exact.py --split all

# Long 200-epoch diagnostic on all 39 folds x 5 seeds
.venv/bin/python scripts/long_training_diagnostic.py --max-epochs 200 --folds all
```

## Repository layout

Five packages with a strict one-way DAG (`vol-core` -> `vol-data` /
`vol-features` / `vol-models` -> `vol-eval`):

| Package | Responsibility |
| --- | --- |
| `vol-core` | Pure primitives: normalized decay monoid, BNS, QLIKE, Result ADT, SHA-256 hashing, validation/audit helpers. |
| `vol-data` | XNYS calendar, schemas, bronze/silver QA gates, Alpaca/CBOE adapters, atomic lake IO and SHA-256 manifests. |
| `vol-features` | Causal 09:25 ET panel: target/memory kernels, lagged vol surface, strict-cutoff news counts, most-recent-64 24h text window. |
| `vol-models` | Convex QLIKE GLM anchor, checkpoint-isolated ChronoBERT cache/tensors, and exact `AnchoredNewsVolatilityNet` cross-attention model. |
| `vol-eval` | Rolling fold geometry, causality/leakage gates, OOF evaluation (QLIKE, DM-HLN, MCS, guardrails, verdict), audits, REFORMS artifacts, CLI. |

## Verification

```bash
.venv/bin/ruff check packages tests scripts
.venv/bin/ruff format --check packages tests scripts
.venv/bin/basedpyright --warnings
.venv/bin/pyrefly check
.venv/bin/tach check
.venv/bin/pytest -q
```

Tests cover the decay monoid, BNS identity, QLIKE convexity/scale equivariance,
strict cutoff buckets and most-recent-64 windows, exact
`AnchoredNewsVolatilityNet` architecture invariants (PLR, QK-RMSNorm decayed
cross-attention with zero-value sink, SwiGLU, TabM-mini `K=16` variance-space
ensemble, step-0 anchor parity/gate gradient, AdamW groups, deterministic
training), fold/checkpoint isolation, causality prefix invariance, raw-input
cross-checks, and deterministic synthetic end-to-end smoke behavior.

## Generated outputs

Pipeline and standalone experiment outputs are written under `run_*` directories
and are intentionally gitignored:

- `run_market/cross_attention_exact/TRAINING_REPORT.md` — full exact-model
  training report (standard 39-fold run + all-fold 200-epoch diagnostic).
- `run_market/cross_attention_exact/fold_diagnostics.json` and `fold_XX.npz` —
  per-fold/seed metrics and predictions.
- `run_market/cross_attention_exact/long_training_diagnostic/long_training_diagnostic.json`
  — all 39 folds × 5 seeds × 200 epochs of train/val/test/gate/grad/member histories.
- `run_market/cross_attention_exact/news_windows_most_recent_64.parquet` —
  literal most-recent-64 causal text windows.
