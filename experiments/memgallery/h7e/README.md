# BAMO H7e.1 — pre-target protocol and structural inventory

This package freezes the H7e target evaluation protocol and pre-query decisions before reading target question or reference values. It includes a real 94-budget decision lock computed from the previously audited 760-cell history-probe oracle and H7d sequential WTM trajectories. The reference summary is included only to verify H7d reproduction. This is exploratory original-train analysis, not held-out test evaluation.

From the BAMO project root, extract this package to `experiments/memgallery/h7e` and run:

```bash
python experiments/memgallery/h7e/inventory_h7e_targets.py --self-test
python experiments/memgallery/h7e/inventory_h7e_targets.py
```

Defaults assume the unchanged H7a cohort directory, H7d reproduction output, original scenario split, and final oracle ZIP in Downloads. Use `--help` for alternate paths. This script uses the Python standard library only. It opens only the five selected train scenario JSONs after all prior-lock checks. The JSON parser necessarily loads their bytes including QA values; the inventory code uses structural metadata only, never accesses or exports question/reference values. The outputs are `results/memgallery/h7e_target_inventory_v1/{summary.json,candidates.json}`. Send `summary.json` first. Do not start target inference until semantic scope, novelty, aliases and scoring rubrics are locked in the next stage. No overwrite; no episode replacement if no eligible QA. No model calls.

To regenerate the pre-query lock independently (optional, output must be empty), use the original H7d code on PYTHONPATH:

```bash
PYTHONPATH=experiments/memgallery/h7d/scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python experiments/memgallery/h7e/build_target_protocol.py \
  --cohort-summary results/memgallery/history_evaluation_cohort_v2/summary.json \
  --oracle-archive ~/Downloads/bamo_h7_final_oracle_audit_v1.zip \
  --h7d-archive ~/Downloads/BAMO_H7d_results_and_code.zip \
  --output results/memgallery/h7e_protocol_rebuild_v1
```

Compare the decision/protocol files with the packaged versions before further work. Exact bytes reproduced in the preparation environment; another platform may differ in last-bit floating point gaps. The packaged lock remains authoritative. The inventory self-test and real archive/decision feasibility tests passed. Full metadata inventory requires the user's raw selected train JSON and original cohort outputs, which are not present in the preparation environment. No claim about actual target counts yet.
