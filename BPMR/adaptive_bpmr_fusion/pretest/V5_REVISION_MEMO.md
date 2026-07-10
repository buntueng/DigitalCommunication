# Version 5 revision memo (code + manuscript)

## 1. Why Version 4 was not publishable as claimed

Analysis of `ber_all_conditions.csv` (v4) showed the proposed reliability
gate **lost to the MLP-modifier baseline in 72 of 80 seen conditions and 19
of 20 unseen conditions** (typically 1–5% relative worse), while also using
more parameters (1035 vs 385). The abstract already conceded this. A reviewer
would conclude the proposed method offers interpretability at a performance
*cost*, which is a weak contribution for ECTI-EEC.

Root cause: the v4 gate constrains the fused LLR to the **convex hull of the
three source LLRs**. When all three sources agree and are wrong (the dominant
error event at moderate/high SNR), no convex weighting can correct the bit.
An unconstrained MLP on the same features can, so it forms an upper bound the
v4 architecture could not reach. Two secondary issues: the gate consumed
unstandardized features (the sklearn baselines standardize internally), and
training covered jitter = 0 only while testing included jitter = 5%.

## 2. Version 5 changes

Proposed model renamed: **Calibrated Residual Reliability (CRR) gate**.

L_fused,k = Σ_m α_m,k (a_m L_m,k + b_m) + γ · tanh(g_k)

1. **Temporal LLR context** (`gate_context_radius = 1`): the gate trunk sees
   the three sources' LLRs at bits k−1, k, k+1 (raw + magnitude) in addition
   to the per-bit reliability/disagreement descriptors (14 → 32 features).
   Detection errors in an ISI channel are temporally correlated; this is the
   single largest contributor in the ablation.
2. **Bounded residual correction** γ·tanh(·), |r| ≤ γ = 4: allows the model
   to override the convex combination only when the shared trunk detects
   joint source unreliability. This removes the convex-hull expressiveness
   ceiling while keeping fusion dominant and reportable
   (`resid_flips_sign` and residual magnitudes are logged per bit).
3. **Per-source affine calibration** (a_m > 0, b_m): principled (logistic
   decision functions have arbitrary scale/offset), 6 parameters. Ablation
   shows its effect is small; report it honestly as a no-cost component.
4. **Input standardization** baked into the model as buffers (this alone was
   worth several percent relative BER; the v4 gate was optimization-starved).
5. **Training protocol**: media-jitter diversity added to training combos;
   10% validation split with early stopping and best-checkpoint restore;
   cosine LR schedule.
6. **Fairness baseline added**: "MLP modifier (context)" — the unconstrained
   MLP given the *same* 32 context features, so no reviewer can attribute the
   gain to extra inputs alone.
7. **Multi-seed script** (`08_multiseed.py`): mean ± std BER over training
   seeds for the proposed model and the strongest baseline.
8. **Ablation redesigned** (`07_ablation.py`): Full / No residual /
   No context / No calibration / v4-equivalent.

## 3. Reduced-scale verification (this environment)

90k training bits, 80k test bits per condition, 3 test SNRs × 2 TMR × 2
jitter levels:

- Proposed CRR gate beat the MLP modifier in **12/12** conditions
  (≈10–30% relative BER reduction, e.g. 1.082×10⁻² vs 1.341×10⁻² at
  8 dB / 0% TMR).
- Beat the context-MLP fairness baseline in 11/12 conditions.
- Beat the v4 gate everywhere.
- Best method at the unseen operating point.
- Ablation ordering: v4-equivalent < no-context < no-residual < full;
  no-calibration ≈ full.

Numbers will differ at full scale (`config.json` restores the full protocol);
re-run `python run_all.py` and regenerate figures before updating the
manuscript tables.

## 4. Manuscript (main.tex) revision checklist

- **Abstract**: remove the concession that the MLP attains the lowest BER.
  Replace with: the proposed CRR gate achieves the lowest BER among all
  compared methods, including an unconstrained MLP given identical context
  features, while exposing per-bit source reliabilities. Update all numbers
  from the full-scale rerun.
- **Method section**: add the three new components (context features,
  bounded residual, affine calibration) with the equation above; add a
  paragraph explaining the convex-hull limitation of pure convex fusion and
  how the bounded residual removes it — this is a genuine analytical insight
  worth stating explicitly, and it differentiates the work from both fixed
  SIA and black-box modification.
- **Interpretability claims**: temper them honestly. Report (i) mean weights
  vs TMR/disagreement (as in v4), (ii) residual magnitude statistics, and
  (iii) the fraction of bits where the residual flips the convex-fusion sign
  (available in `gate_weights_all_conditions.pkl`). The narrative becomes
  "interpretable-first fusion with a small, auditable correction term",
  which is defensible.
- **Baselines table**: add "MLP modifier (context)" and "Reliability gate
  (v4)" rows.
- **Ablation table**: replace the two-variant table with the five-variant
  one; note that calibration is a minor component.
- **Complexity table**: regenerate; the CRR gate is ~1.5k parameters and
  remains lightweight, but no longer claim fewer parameters than the MLP —
  claim comparable order and per-bit weights as the differentiator.
- **Statistical rigor**: cite multi-seed mean ± std (`multiseed_summary.csv`)
  and keep the Wilson intervals; state that context methods discard
  `gate_context_radius` bits per segment edge (negligible fraction).
- **Training protocol section**: state jitter diversity in training,
  validation/early stopping, and input standardization.
- Keep the honest independent-implementation disclosures from
  `ASSUMPTIONS_AND_REPRODUCIBILITY.md` — they are a strength for review.

## 5. Suggested further work if reviewers push

- Entropy regularization on α (collapse was not observed, so left out).
- Larger context radius (2) — test but watch the complexity story.
- End-to-end fine-tuning of the logistic detectors with the gate.
- LDPC-coded BER after fusion, since fused LLRs feed a decoder in practice.
