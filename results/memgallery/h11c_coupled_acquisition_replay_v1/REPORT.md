# H11c — Coupled acquisition replay

Primary rho=.5, equal episode macro. All methods evaluated with min-C policy.

| Method | min-C AUC | midpoint excess AUC | max-C AUC |
|---|---:|---:|---:|
| active_witness | 0.194301 | 0.084946 | 0.413368 |
| coupled_expected_final | 0.240528 | 0.107844 | 0.446701 |
| coupled_expected_shared | 0.182532 | 0.075450 | 0.419618 |
| expected_gap_final_budget | 0.242282 | 0.107844 | 0.446701 |
| expected_gap_shared | 0.203048 | 0.085912 | 0.383160 |
| random | 0.355242 | 0.122883 | 0.558542 |
| singleton_priority | 0.351768 | 0.056717 | 0.534896 |

## Limits
- Retrospective H9 development replay; no independent tasks.
- Same min-C policy applied to all acquisition methods; old policy reported separately.
- One-step expectation under uncalibrated discrete singleton prior; no multi-step optimality guarantee.
- Byte-weighted AUC excludes terminal endpoint; maximum certificate includes it.
- Stopping zero uses 1e-10 numerical tolerance; unreached thresholds censored at full calls.
- Baseline selection times from H11a archive and new times from this run are not matched hardware benchmarks.
- Five episodes; incomplete target coverage; no scalability claim.
