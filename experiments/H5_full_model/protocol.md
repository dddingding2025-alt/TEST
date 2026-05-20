# H5: Full Model

## Hypothesis

The best combination of N1-aware loss, context length, spectral branch, and transition supervision will exceed the reproduced baseline macro-F1 while improving N1 F1.

## Protocol

1. Combine the best settings from H1-H4.
2. Run full Sleep-EDF-20 subject-wise evaluation.
3. Run full Sleep-EDF-78 subject-wise evaluation.
4. Report mean and standard deviation across folds.
5. Produce ablations by disabling one component at a time.

## Acceptance Criteria

Improves macro-F1 over reproduced baseline and improves N1 F1. If published MASS numbers are not surpassed, report this honestly and use error analysis to explain the remaining gap.
