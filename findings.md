# Research Findings

## Research Question

Can explicit spectral-temporal context and N1-aware optimization improve macro-F1 and N1 F1 on Sleep-EDF-20/78 beyond current full-signal SOTA?

## Current Understanding

N1 is not just a minority-class problem. Literature and common confusion matrices indicate that N1 behaves like a short transitional state with weak single-epoch evidence. It is frequently confused with W, N2, and sometimes REM. This motivates a combined treatment: better local frequency representation, longer surrounding context, and N1-sensitive optimization.

## Key Results

No training results yet. The workspace now contains executable infrastructure for reproducible baselines and ablations.

## Patterns and Insights

- Accuracy alone is insufficient for this project; macro-F1 and N1 F1 are the controlling metrics.
- Subject-wise splits are mandatory. Any epoch-random split would overstate performance.
- The first trustworthy result must reproduce a baseline confusion matrix before claiming improvements.

## Lessons and Constraints

- Use Sleep-EDF-20 for fast iteration and Sleep-EDF-78 for confirmation.
- Keep experiments single-GPU friendly; default context windows and model width are deliberately modest.
- Avoid deleting generated artifacts in bulk. If cleanup is needed, delete single explicit files only.

## Open Questions

- Does N1-aware loss increase recall at the cost of precision, and is the macro-F1 tradeoff acceptable?
- Which context window captures transition structure best under Sleep-EDF-20 and Sleep-EDF-78?
- Does a spectral branch add information beyond a strong raw temporal encoder?

## Optimization Trajectory

Pending baseline runs.
