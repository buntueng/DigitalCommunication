# Version 4 assumptions and reproducibility notes

## Directly anchored to the BPMR literature and 2023 ECTI-EEC anchor paper
- 4H2T conceptual receiver setting.
- 2D Gaussian BPMR channel.
- AWGN.
- TMR robustness evaluation.
- position-jitter media-noise evaluation.
- soft-information fusion/refinement motivation.

## Independent implementation choices
- exact 2D-SOVA is not reproduced;
- exact pre-designed equalizer bank is not reproduced;
- exact TMR predictor is not reproduced;
- the equalizer is an independently fitted 2D ridge/MMSE filter;
- the detector sources are calibrated logistic same-target soft detectors;
- position jitter is implemented transparently and should not be claimed identical to the anchor simulator.

## Version 4 source design
Three physically diversified same-target views are used:
- upper-side ITI view;
- along-track ISI view;
- lower-side ITI view.

The purpose is to prevent the redundancy found in Version 3, where one target-only view was largely dominated by richer neighboring-track views.

## Safe manuscript wording
> An independently implemented 4H2T BPMR simulation framework with physically diversified same-target soft detectors was used to compare fixed, heuristic, learned, and sample-adaptive reliability fusion mechanisms.

Avoid claiming exact numerical reproduction of the 2023 paper.

## Version 5 additions
- Gate input standardization is stored in the model checkpoint.
- Training data includes media-jitter diversity (0% and 5%).
- Context-based methods discard `gate_context_radius` bits at each segment
  edge; BER is computed on the aligned truth, and the discarded fraction is
  negligible relative to the test length.
- The bounded residual term is limited to |r| <= resid_scale so that the
  convex reliability fusion remains the dominant decision mechanism.
