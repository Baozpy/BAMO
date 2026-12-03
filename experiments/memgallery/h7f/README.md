# H7f — Post-hoc transfer risk diagnostics

Use Python with NumPy and SciPy. No Ollama, no model requests, no test data.

Install both scripts into the same directory. Run:

```bash
python evaluate_h7f_transfer_risk.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evaluate_h7f_transfer_risk.py --output results/memgallery/h7f_transfer_risk_v1
```

The default archives are the three unchanged original ZIPs in ~/Downloads; override with --proxy, --target, --history. Output directory must be empty. The script verifies their hashes and the unchanged H7e dependency. It computes 94 budget features, 164 target-budget diagnostic rows, and 658 novel-target policy rows. Results use the H7e budget/episode/scenario aggregation. Terminal budgets are included in scenario maximum calibration scores but have zero integration weight. The four held-out folds calibrate on three other novel scenarios only. The full proxy matrix is used, not partial acquisition estimates. No hyperparameter sweep. All decisions are limited to switching between the already locked robust choice and Recent-first. The proxy-only positive margin rule is exploratory, not a safety guarantee. The three LOSO methods calibrate global contrast discrepancy, discrepancy minus proxy leave-one-probe-out discrepancy, and one-sided pair residual, respectively. The latter covers the fixed policy pair only, not arbitrary allocations. Universal discrepancy 2 is a conservative deterministic bound. For uncalibrated baselines, the CSV `covered` field is a placeholder 1, not measured coverage. `proxy_margin_only` checks pair residual <=0. Coverage is not a statistical guarantee; the cohort was already observed and scenarios are few. Numeric rank uses ceil((n+1)(1-alpha)); n=3 gives rank 3 for alpha=.25 and rank 4 (infinite threshold) for .10 and .05. The finite 75% level would require exchangeable scenario scores, which is not established. Results reproduced twice byte-for-byte in the execution environment; cross-platform floating point differences are expected. No targets or rubrics changed.
