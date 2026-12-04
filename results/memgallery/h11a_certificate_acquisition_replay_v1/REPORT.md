# H11a — Certificate acquisition replay

Development only; no new model calls. Primary rho=0.5, equal episode weighting.

| Method | Gap acquisition AUC | Midpoint excess AUC | Excess upper AUC | Selection seconds per episode |
|---|---:|---:|---:|---:|
| active_witness | 0.243656 | 0.083636 | 0.126530 | 0.2727 |
| expected_gap_final_budget | 0.290226 | 0.117252 | 0.160548 | 0.1216 |
| expected_gap_shared | 0.247969 | 0.092463 | 0.135248 | 0.1150 |
| random | 0.404388 | 0.124225 | 0.167318 | 0.0003 |
| singleton_priority | 0.371128 | 0.055807 | 0.098881 | 0.0003 |

## Limits
- One partial observed calibration cell remains an interval; terminal gap need not be zero.
- All methods use the same min-upper-bound policy; comparisons isolate acquisition ordering.
- Exact one-step expected reduction only under the fixed discrete prior; not optimal multi-step acquisition or worst-case guarantee.
- Compute times measure acquisition selection, not inference. Equal calls are not equal tokens/latency.
- Five episodes only; target coverage incomplete. H9 was used for method development. No held-out transfer claim.
