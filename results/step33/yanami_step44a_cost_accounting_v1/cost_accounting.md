# Step44A — fixed-panel cost accounting

Post-hoc receipt accounting only. The Step43F primary remains unsupported.

| Comparison | Correct difference | Candidate writer attempts | Control writer attempts | Candidate query calls | Control query calls |
|---|---:|---:|---:|---:|---:|
| Cap 0: BASE→L vs direct L | -4 | 200 | 9 | 241 | 200 |
| Cap 0: BASE→M vs direct M | +0 | 200 | 199 | 200 | 200 |
| Cap 1: BASE→L vs direct L | -4 | 200 | 0 | 245 | 200 |
| Cap 1: BASE→M vs direct M | +0 | 200 | 165 | 207 | 200 |
| Cap 2: BASE→L vs direct L | -4 | 200 | 0 | 245 | 200 |
| Cap 2: BASE→M vs direct M | -5 | 200 | 3 | 244 | 200 |

See summary.json for receipt coverage, per-pass and one-time costs, and fixed-horizon sensitivity.

## Limits
- Replayed query costs add the actual receipt fields for each reached endpoint, charging repeated requests. No new policy execution.
- Target identities fixed by experiment. Hypothetical prewrite: all 200 target attempts for BASE policies; direct pixel policies only targets whose pixel cannot fit at that cap; D only and unrestricted pixel endpoints no writes. Missing note attempt charged; no target discovery or all-history write costs included.
- Each horizon is repeated passes of the SAME 200-query mix, costs held fixed. This is an accounting sensitivity, not a prediction of actual caching, future query arrival, accuracy, speed, or amortized deployed system benefit.
- Per-request logical cap applies to inference routes only; writer overhead is a separate phase. No aggregate-byte budget, actual disk/GPU footprint, token-memory or energy result.
- Reported prompt_eval_count and optional cached_count are separate as recorded; no assumption about cached token semantics. Missing optional fields are not zero-filled or used for a break-even.
- Server total_duration_ns is vendor telemetry. Receipt wall_seconds includes /api/chat, /api/ps and parsing but excludes pre-call identity checks and journal IO. Different run order/cache/thermal state and sequential fallback effects are unmeasured. Summed times are receipt proxies, NOT live latency.
- Model-assisted authored/verified questions, known target alias, frozen original primary failed. All new contrasts are descriptive costs only; no selected winner or method change.
