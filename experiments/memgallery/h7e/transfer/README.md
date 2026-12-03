# H7e.4 — Locked proxy-to-target transfer
Exploratory original-train cohort, no new model inference. Requires Python 3.9+, NumPy, SciPy. The three input archives are verified against their exact SHA256 locks. The actual target audit was rebuilt separately and all 367 ZIP members matched byte for byte. The transfer script was run twice and all output files matched byte for byte in this environment. It independently checks full robust, nominal and recent-first choices against the pre-query lock; uses the already locked WTM checkpoints without re-running H7d. No target-dependent change of pre-query choices.

Run from BAMO root after extracting this archive into experiments/memgallery/h7e/transfer:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/memgallery/h7e/transfer/evaluate_h7e_transfer.py --output results/memgallery/h7e_transfer_v1
```

Defaults expect the three original archives in ~/Downloads. Use --proxy, --target, --history for alternate paths. Output must be empty. Exact archive bytes required (do not rezip). Reference output is provided in reference/. Numerical LP differences at floating-point tolerance across platforms are acceptable. No Ollama needed.

Aggregation: integrate over actual memory budget intervals, equal targets per episode, equal eligible episodes per scenario, equal eligible scenarios. Last breakpoint is separately reported. Novel and overlap evaluated separately; ep03 is excluded from target metrics, retained in coverage. Target mean oracle is subset-specific and hindsight-only, whereas per-question oracle can choose differently for each question. Query-aware lexical is an extra-information baseline using only question tokens and retained user/assistant text; token overlap count with cheapest tie, no stopword filtering as locked. LP discrepancy is retrospective and not a deployable calibrated bound. Bound uses actual robust regret of fixed rho=.5 policy evaluated at each rho, not a reoptimized policy. Values above 1 are loose (regret itself is <=1). Modality grouping uses dataset point type, not measured visual dependence. No independent reviewer, no inference on statistical significance, no Step26D access. Negative primary result retained.

Reference summary contains macro values; policy, modality, contrast and partial CSVs include target/episode/scenario/macro levels. budget_target_methods.csv includes paired robust-minus-method, gains versus recent, and signed difference from subset-mean oracle (not nonnegative per-question regret). coverage.csv includes all six episodes.
