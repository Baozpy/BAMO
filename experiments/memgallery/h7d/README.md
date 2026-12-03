# BAMO H7d — Cross-episode certified acquisition replay

Input: exact uploaded `bamo_h7_final_oracle_audit_v1.zip`, SHA256
`7bde7623335a44088c3ae362eada0a3f54972cd848f6ff741caf04a9a8966bc4`.
Observed matrix canonical SHA256:
`83232b5514945f1a0794194e05a9f80a3a3d993bc7117fdc82d59f157d19b1da`.

This is exploratory, within-dataset replay over six original-train episodes in five distinct scenarios. No model calls, no target QA and no Step 26D access. The simulator loads the full observed oracle for retrospective metrics and acquired-cell revelation; acquisition selectors receive only current interval bounds, masks, the known budget domain and their RNG. Gate-known uses the same predeclared structural zeros for every policy. A successful response's recorded token count and request duration are reused counterfactually; historical transport failure overhead is excluded from policy costs and retained in the source audit. Exactness is conditional on the fixed rubric and single reviewer. Context counters are diagnostic, not proof of no truncation.

Methods and seeds match the H7a v2 lock. Stop at numerical all-budget certification, with a zero tail for gap and excess AUC on the full matrix-cell horizon. Seeds are averaged within episode, then episodes within scenario, then equal-weight scenario macro. The joint objective uses a prefix-domain vectorization with parity tests against the unchanged H6f objective. Timing of acquisition planning is machine-dependent and is not fresh model inference latency.

## Run locally

Requires Python 3 and NumPy. Keep the three H6 modules beside the H7d scripts. The CLI checks their locked hashes and the archive hash.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/evaluate_h7_cross_episode.py --archive ~/Downloads/bamo_h7_final_oracle_audit_v1.zip --self-test
python scripts/evaluate_h7_cross_episode.py --archive ~/Downloads/bamo_h7_final_oracle_audit_v1.zip --output replay_local --workers 4
python scripts/diagnose_h7_replay.py --archive ~/Downloads/bamo_h7_final_oracle_audit_v1.zip --results replay_local --output diagnostics_local
python scripts/verify_h7_reference_parity.py --archive ~/Downloads/bamo_h7_final_oracle_audit_v1.zip --results replay_local --output diagnostics_local/reference_trajectory_parity.json
```

All output destinations must be fresh. `replay/` is the actual completed reference run (4014 runs, 84051 acquired batches, 88065 trajectory rows); `diagnostics/` contains separate post-hoc diagnostics. The certificate-necessary-cell count is only a lower bound for the specified interval certificate, not all possible certificates. Neither diagnostic was used to change policy parameters or score rewards. 
