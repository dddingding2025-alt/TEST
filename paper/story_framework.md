# Paper Story Framework

## Working Title

N1-Aware Spectral-Temporal Contextual Learning for Single-Channel Sleep Staging

## Abstract Skeleton

Single-channel sleep staging models report strong overall accuracy on Sleep-EDF, but N1 remains unreliable. We argue that N1 errors arise from a combination of class rarity, transitional ambiguity, and insufficient local epoch evidence. We introduce a lightweight spectral-temporal contextual model with N1-aware loss and transition auxiliary supervision. On Sleep-EDF-20 and Sleep-EDF-78, we evaluate macro-F1, N1 F1, and transition-specific errors against MASS, AttnSleep, and compact sequence baselines.

## Figures

1. N1 confusion analysis from baseline.
2. Model overview: raw branch, spectral branch, context encoder, transition head.
3. Macro-F1 and N1 F1 across ablations.
4. Transition error breakdown around W/N1/N2/REM boundaries.

## Main Claim

N1 improves most when the model is optimized for both rarity and transition structure; neither class weighting nor context alone is sufficient.
