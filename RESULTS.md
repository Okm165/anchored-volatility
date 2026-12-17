# Results — `AnchoredNewsVolatilityNet`

[Back to project overview](README.md)

Only the final `AnchoredNewsVolatilityNet` cross-attention model was trained:
**39 folds × 5 seeds = 195 fits** (`112,574` parameters/seed, `562,870`/fold),
with the literal most-recent-64 causal 24h text window (strict
`created_at_utc < tau_t`) and 8 `M0` market features. Its fold-local convex GLM
anchor is the only baseline fitted; no separate ladder models were trained.

The implementation follows the final model contract: plain float32
`nn.Linear` anchor, float32 forward pass, float64 QLIKE loss and variance-space
aggregation, and 3 AdamW groups (`lr_anchor=1e-4`, anchor `wd=1e-2`).

> **Verdict:** the model is not promoted as a validated improvement over the
> fold-local QLIKE Gamma-GLM anchor.

## Standard early-stopped recipe

`max_epochs=80`, `patience=15`, seeds `(11, 22, 33, 44, 55)`.

| Split | n | Anchor | Full | No-news | Permuted | Full-anchor DM p | Full-no_news p | Full-permuted p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev | 296 | 0.190650 | 0.192127 | 0.191395 | 0.191826 | 0.0245 | 0.0756 | 0.0864 |
| Lockbox | 486 | 0.287876 | 0.287943 | 0.285147 | 0.288076 | 0.9822 | 0.1454 | 0.9052 |

- **Dev:** 5/15 folds improved over the anchor; bootstrap 95% CI of mean
  full-anchor delta `[+0.000292, +0.002834]` (`P(delta < 0) = 0.008`); the text
  branch is worse than zero-news.
- **Lockbox:** 13/24 folds improved; full-anchor delta `+0.000067`
  (DM p `0.9822`); bootstrap 95% CI `[-0.006287, +0.005351]`; the text branch is
  worse than zero-news, and real news is indistinguishable from date-permuted
  news.
- Early stopping restored the step-0 anchor on `46/75` dev seed fits and
  `12/120` lockbox fits.

## Long-horizon diagnostic

All 39 folds × 5 seeds × 200 epochs, without early stopping (39,000 final-model
epoch evaluations; elapsed `949s` on ROCm).

- **Train QLIKE (median):** dev `0.1435 -> 0.0226`, lockbox `0.1509 -> 0.0183`.
- **Test QLIKE (median):** dev `0.1854 -> 0.3342` (`1.75×` anchor), lockbox
  `0.2327 -> 0.3149` (`1.41×` anchor).
- **Validation QLIKE (median):** dev `0.1296 -> 0.2642`, lockbox
  `0.2352 -> 0.3410`.
- **Gate magnitude (median `|tanh(gate)|`):** dev `0.0010 -> 0.0711`, lockbox
  `0.0010 -> 0.0717`, ranges `[0.0555, 0.0799]` / `[0.0632, 0.0792]`; the gate
  grows monotonically and never self-limits. TabM member std remains active
  (`~0.065/0.067`).
- **Epochs:** median best validation epoch is `18` dev / `28` lockbox; median
  epoch of minimum test QLIKE is `27` / `40`. At epoch 200 only `13.3%` (dev) /
  `17.5%` (lockbox) of seeds have test QLIKE below their fold anchor.

**Conclusion.** The large cross-attention model memorizes the 478-day inner
train set within a few dozen epochs; validation and test curves peak early and
diverge. Exact early stopping prevents catastrophic loss but does not produce a
robust generalizing text signal.

The full generated report is written locally to
`run_market/cross_attention_exact/TRAINING_REPORT.md` and is gitignored along
with the raw per-fold diagnostics and epoch curves.
