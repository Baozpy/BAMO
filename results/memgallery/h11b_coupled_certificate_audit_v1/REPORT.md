# H11b — Coupled certificate audit

Same H11a observations; no new model calls. Primary rho=.5.

| Method | Checkpoint | Old gap | Coupled incumbent | Coupled optimum | Old midpoint excess | Coupled midpoint excess |
|---|---:|---:|---:|---:|---:|---:|
| active_witness | 0.00 | 0.539888 | 0.539888 | 0.539888 | 0.224981 | 0.224981 |
| active_witness | 0.25 | 0.322715 | 0.290773 | 0.285184 | 0.095337 | 0.101248 |
| active_witness | 0.50 | 0.225537 | 0.138625 | 0.129204 | 0.046020 | 0.049298 |
| active_witness | 0.75 | 0.043513 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| active_witness | 1.00 | 0.043513 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| expected_gap_final_budget | 0.00 | 0.539888 | 0.539888 | 0.539888 | 0.224981 | 0.224981 |
| expected_gap_final_budget | 0.25 | 0.485367 | 0.483412 | 0.442663 | 0.219665 | 0.222943 |
| expected_gap_final_budget | 0.50 | 0.246470 | 0.218879 | 0.204434 | 0.095337 | 0.096653 |
| expected_gap_final_budget | 0.75 | 0.104988 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| expected_gap_final_budget | 1.00 | 0.043513 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| expected_gap_shared | 0.00 | 0.539888 | 0.539888 | 0.539888 | 0.224981 | 0.224981 |
| expected_gap_shared | 0.25 | 0.454360 | 0.439925 | 0.421517 | 0.230216 | 0.230216 |
| expected_gap_shared | 0.50 | 0.200356 | 0.122648 | 0.117420 | 0.046020 | 0.047337 |
| expected_gap_shared | 0.75 | 0.043513 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| expected_gap_shared | 1.00 | 0.043513 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| random | 0.00 | 0.539888 | 0.539888 | 0.539888 | 0.224981 | 0.224981 |
| random | 0.25 | 0.515556 | 0.507935 | 0.506168 | 0.190082 | 0.192048 |
| random | 0.50 | 0.452956 | 0.413318 | 0.402364 | 0.127229 | 0.126628 |
| random | 0.75 | 0.315093 | 0.228292 | 0.214943 | 0.066041 | 0.060902 |
| random | 1.00 | 0.043513 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| singleton_priority | 0.00 | 0.539888 | 0.539888 | 0.539888 | 0.224981 | 0.224981 |
| singleton_priority | 0.25 | 0.511327 | 0.511327 | 0.511327 | 0.110363 | 0.110363 |
| singleton_priority | 0.50 | 0.433073 | 0.433073 | 0.433073 | 0.015027 | 0.015027 |
| singleton_priority | 0.75 | 0.207231 | 0.129343 | 0.121561 | 0.000000 | 0.000000 |
| singleton_priority | 1.00 | 0.043513 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

## Limits
- Matched H11a acquisition traces, not a new acquisition algorithm. Checkpoints, not full trajectory AUC.
- Finite box over existing synthetic tasks, not future-task coverage or calibrated population guarantee.
- Piecewise-linear exactness in real arithmetic; floating point tolerance, no formally verified numerical certificate.
- Five episodes; target coverage incomplete, H9 development reused.
- Only small enumerated action sets; no scalable search guarantee.
- Midpoint excess descriptive; one original partial interval remains.
