# Adaptive BPMR Fusion Version 5

Version 5 replaces the pure convex reliability gate of Version 4 with the
**Calibrated Residual Reliability (CRR) gate**:

    L_fused,k = sum_m alpha_m,k (a_m L_m,k + b_m) + gamma * tanh(g_k)

- `alpha` : per-bit softmax reliability weights over the three physically
  diversified same-target sources (upper-ITI, along-ISI, lower-ITI) --
  the interpretable core retained from v4.
- `(a_m, b_m)` : per-source affine calibration (a_m > 0).
- `gamma * tanh(g_k)` : bounded residual correction (|r| <= gamma) that can
  override the convex combination only when all sources are jointly
  unreliable. This removes the convex-hull expressiveness ceiling that made
  the v4 gate lose to the unconstrained MLP modifier.

The gate input now includes temporal LLR context (neighboring bits, raw and
magnitude) in addition to the per-bit reliability/disagreement descriptors.
Feature standardization is stored inside the model checkpoint.

Training uses SNR, TMR **and media-jitter** diversity, a validation split
with early stopping, and a cosine learning-rate schedule.

New baselines: "MLP modifier (context)" (unconstrained MLP with identical
context features -- fairness baseline) and "Reliability gate (v4)".

## Run

```
python run_all.py
```

Steps: channel validation -> training data -> model training -> seen-grid
experiments -> unseen-condition experiment -> complexity -> ablation
(Full / No residual / No context / No calibration / v4-equivalent) ->
multi-seed statistics.

## Main outputs

- `results/csv/ber_all_conditions.csv`
- `results/csv/unseen_conditions.csv`
- `results/csv/complexity.csv`
- `results/csv/ablation.csv`
- `results/csv/multiseed_summary.csv`
- `results/csv/gate_weights_all_conditions.pkl` (weights, residuals,
  residual sign-flip indicator per bit)

## Validation criteria before manuscript update

1. Proposed CRR gate <= MLP modifier BER in essentially all conditions.
2. Proposed CRR gate competitive with MLP modifier (context) -- the
   fairness upper baseline.
3. Ablation ordering: v4-equivalent < no-context < no-residual < full.
4. Gains persist at unseen SNR/TMR points.
5. Residual sign-flip fraction is small (fusion remains dominant).

See `V5_REVISION_MEMO.md` for the v4 diagnosis and manuscript checklist.
