# Literature Survey: N1-Aware Sleep-EDF Sleep Staging

## Target Papers and Relevance

| Paper | Main Use | Notes for This Project |
|---|---|---|
| DeepSleepNet | Historical baseline | CNN epoch encoder plus sequence learning; establishes the importance of temporal context. |
| TinySleepNet | Efficient baseline | Compact model useful for single-GPU comparison and protocol sanity checks. |
| SeqSleepNet | Sequence baseline | Explicit sequential modeling supports the H2 context hypothesis. |
| SleepEEGNet | EEG-specific architecture | Useful for spectral/temporal design decisions. |
| AttnSleep | Strong open-source baseline | Multiresolution CNN and attention on single-channel EEG; reproducible reference. |
| SleepContextNet | Context-focused staging | Supports the claim that surrounding epochs improve ambiguous stages. |
| MASS | Current SOTA target | Reports Sleep-EDF-20 ACC 85.93 / MF1 80.11 and Sleep-EDF-78 ACC 80.34 / MF1 75.02. |
| Recent sleep staging surveys | Error taxonomy | Use to frame N1 as rare, transitional, and visually ambiguous. |

## N1 Failure Mechanisms

- Class imbalance: N1 is typically much rarer than W, N2, and REM, so standard cross-entropy under-optimizes it.
- Transitional ambiguity: N1 often occurs between wake and stable sleep, so a single 30-second epoch may not carry enough evidence.
- Label uncertainty: Human scoring near stage boundaries is less stable than for N2/N3.
- Representation mismatch: Raw 30-second convolutions can learn useful filters, but frequency-band structure is a strong prior for EEG.

## Existing Solutions

- Sequence models over neighboring epochs: RNN, Transformer, temporal convolution, attention pooling.
- Class reweighting and focal loss: improves rare-stage recall, but can damage precision if overused.
- Multiresolution encoders: capture both short waveform patterns and longer oscillatory structure.
- Post-processing: smoothing improves plausibility, but must be derived only from training/validation data.

## Planned Novelty

Treat N1 as a combined rare-transition problem. The method should improve N1 through three coordinated signals: class-aware loss, context-aware sequence modeling, and transition-aware auxiliary supervision.
