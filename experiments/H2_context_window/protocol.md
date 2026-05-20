# H2: Context Window Length

## Hypothesis

Longer context windows improve N1 boundary decisions by adding surrounding sleep-structure evidence.

## Protocol

Sweep context windows `{5, 11, 21, 41}` epochs using the same encoder and loss. Keep batch size adjusted to fit one consumer GPU.

## Metrics

Macro-F1, N1 F1, transition-specific error rate, confusion matrix around W/N1/N2/REM.
