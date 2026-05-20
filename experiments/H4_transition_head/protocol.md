# H4: Transition Auxiliary Head

## Hypothesis

Auxiliary transition prediction improves N1 recognition by forcing the shared representation to encode boundary structure.

## Protocol

Train with transition loss weights `{0.05, 0.10, 0.15, 0.30}`. Compare against the same model without the auxiliary head.

## Metrics

Macro-F1, N1 F1, transition error around W-N1, N1-N2, N2-N1, and REM-N1.
