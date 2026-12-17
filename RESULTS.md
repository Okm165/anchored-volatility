# Exact cross-attention model — results summary

Only the final `AnchoredNewsVolatilityNet` cross-attention model was trained:
**39 folds × 5 seeds = 195 fits** (`112,574` parameters/seed, `562,870`/fold),
with the literal most-recent-64 causal 24h text window (strict
`created_at_utc < tau_t`) and 8 M0 market features. Its fold-local convex GLM
anchor is the only baseline fitted; no separate ladder models were trained.
The implementation follows the final model contract: plain float32
`nn.Linear` anchor, float32 forward pass, float64 QLIKE loss and variance-space
aggregation, 3 AdamW groups (`lr_anchor=1e-4`, anchor `wd=1e-2`).

Full report: `run_market/cross_attention_exact/TRAINING_REPORT.md`.

## Standard early-stopped recipe (80 max epochs, patience 15)

| Split | n | Anchor | Full | No-news | Permuted | Full-anchor DM p | Full-no_news p | Full-permuted p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev | 296 | 0.190650 | 0.192127 | 0.191395 | 0.191826 | 0.0245 | 0.0756 | 0.0864 |
| Lockbox | 486 | 0.287876 | 0.287943 | 0.285147 | 0.288076 | 0.9822 | 0.1454 | 0.9052 |

- Dev: 5/15 folds improved over the anchor; bootstrap 95% CI of
  mean full-anchor delta `[+0.000292, +0.002834]`
  (P(delta<0)=0.008); text branch worse than zero-news.
- Lockbox: 13/24 folds improved; full-anchor delta
  `+0.000067` (DM p `0.9822`);
  bootstrap 95% CI `[-0.006287, +0.005351]`;
  text branch still worse than zero-news and real news indistinguishable from
  date-permuted news.
- Early stopping restored step-0 anchor on 46/75 dev seed fits and
  12/120 lockbox fits.

## Long-horizon diagnostic (all 39 folds × 5 seeds × 200 epochs, no early stopping)

Raw curves: `run_market/cross_attention_exact/long_training_diagnostic/long_training_diagnostic.json`
(elapsed 949s on ROCm; 39,000 final-model epoch evaluations).

- Median train QLIKE: dev `0.1435 -> 0.0226`,
  lockbox `0.1509 -> 0.0183`.
- Median test QLIKE: dev `0.1854 -> 0.3342`
  (`1.75×` anchor), lockbox
  `0.2327 -> 0.3149`
  (`1.41×` anchor).
- Median validation QLIKE: dev `0.1296 -> 0.2642`,
  lockbox `0.2352 -> 0.3410`.
- Median `|tanh(gate)|`: `0.0010 -> 0.0711` (dev),
  `0.0010 -> 0.0717` (lockbox),
  ranges `[0.0555, 0.0799]` /
  `[0.0632, 0.0792]`;
  gate grows monotonically and never self-limits. TabM member std remains active
  (~0.065/0.067).
- Median best validation epoch: 18 dev /
  28 lockbox; median epoch of minimum test QLIKE:
  27 / 40. At epoch 200 only
  13.3% (dev) / 17.5% (lockbox)
  of seeds have test QLIKE below their fold anchor.

Conclusion: the large cross-attention model memorizes the 478-day inner train set
within a few dozen epochs; validation/test curves peak early and diverge; exact
early stopping prevents catastrophic loss but does not produce robust
generalizing text signal. The model is not promoted as a validated improvement.
