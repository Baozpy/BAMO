# H11d.1 — Exact memory-bounded coupled certificate kernel

| Images | Regime | Actions | Retained | New sec | Dense sec |
|---:|---|---:|---:|---:|---:|
| 2 | unknown | 9 | 3 | 0.000305 | 0.00017675000708550215 |
| 2 | sparse_rows_5pct | 9 | 4 | 0.000404 | 0.00018662505317479372 |
| 2 | exact | 9 | 9 | 0.000038 | 0.00017812498845160007 |
| 2 | unique_intervals | 9 | 9 | 0.000366 | 0.00017841695807874203 |
| 3 | unknown | 27 | 3 | 0.000404 | 0.0007711249636486173 |
| 3 | sparse_rows_5pct | 27 | 4 | 0.000362 | 0.001079667010344565 |
| 3 | exact | 27 | 27 | 0.000048 | 0.000693082925863564 |
| 3 | unique_intervals | 27 | 27 | 0.000901 | 0.0005907920422032475 |
| 4 | unknown | 81 | 3 | 0.000490 | 0.007847290951758623 |
| 4 | sparse_rows_5pct | 81 | 7 | 0.000493 | 0.005721334018744528 |
| 4 | exact | 81 | 81 | 0.000046 | 0.00515616696793586 |
| 4 | unique_intervals | 81 | 81 | 0.005357 | 0.005035624955780804 |
| 5 | unknown | 243 | 3 | 0.001088 | 0.053205667063593864 |
| 5 | sparse_rows_5pct | 243 | 15 | 0.001268 | 0.0460067909443751 |
| 5 | exact | 243 | 243 | 0.000063 | 0.05873262509703636 |
| 5 | unique_intervals | 243 | 243 | 0.043087 | 0.05442325002513826 |
| 6 | unknown | 729 | 3 | 0.003644 | not run |
| 6 | sparse_rows_5pct | 729 | 39 | 0.005024 | not run |
| 6 | exact | 729 | 729 | 0.000109 | not run |
| 6 | unique_intervals | 729 | 729 | 0.387188 | not run |
| 7 | unknown | 2187 | 3 | 0.010383 | not run |
| 7 | sparse_rows_5pct | 2187 | 112 | 0.019037 | not run |
| 7 | exact | 2187 | 2187 | 0.000311 | not run |
| 8 | unknown | 6561 | 3 | 0.040654 | not run |
| 8 | sparse_rows_5pct | 6561 | 331 | 0.121214 | not run |
| 8 | exact | 6561 | 6561 | 0.000764 | not run |

## Limits
- Exact real-arithmetic kernel; floating-point tolerance, not formal numerical verification.
- Only single-budget kernel scaling; no new acquisition schedule, no cross-budget amortization, no end-to-end scalability claim.
- Synthetic boxes have no real-task rewards; sparse rows are a deliberately separate regime, not assumed representative.
- Full original action values retained; quotient depends only on currently observed bounds, never hidden reward or future target.
- Memory values are sizes of one specified array, not measured process peak memory.
- Dense timing on same machine only for m<=5; timings minimum of two, not a statistical latency benchmark.
- H9 real-data comparisons are five fixed checkpoints per method/rho/episode, random seed 0 only, not independent episodes.
- Worst-case runtime remains quadratic in retained actions; 3^m candidate enumeration remains.
