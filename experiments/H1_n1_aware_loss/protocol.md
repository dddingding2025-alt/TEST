# H1: N1-Aware Loss

## Hypothesis

Class-balanced focal loss or logit adjustment will improve N1 F1 without reducing macro-F1 by more than 0.5 points.

## Protocol

1. Reproduce raw-only cross-entropy baseline on Sleep-EDF-20.
2. Replace loss with `n1_focal`, sweeping `n1_weight` in `{1.5, 2.0, 3.0}`.
3. Select by validation macro-F1 with N1 F1 as a tie-breaker.
4. Confirm on Sleep-EDF-78 after Sleep-EDF-20 improvement is stable.

## Metrics

Macro-F1, N1 F1, N1 precision, N1 recall, overall accuracy, kappa.
