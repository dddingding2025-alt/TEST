# H3: Spectral-Temporal Encoder

## Hypothesis

Adding compact spectral features improves local epoch representation over raw waveform encoding alone.

## Protocol

Compare raw-only against raw+spectral with identical context window, optimizer, and loss. Use Sleep-EDF-20 for sweep and Sleep-EDF-78 for confirmation.

## Metrics

Macro-F1, per-class F1, training stability, and parameter count.
