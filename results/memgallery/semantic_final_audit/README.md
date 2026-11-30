# Step 26C.6 final audit

Run from the BAMO repository after extracting this archive into
`results/memgallery/semantic_final_audit/`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python results/memgallery/semantic_final_audit/audit_semantic_utility.py \
    --reward-zip ~/Downloads/bamo_memgallery_semantic_utility.zip \
    --design-dir results/memgallery/semantic_utility_design \
    --input-dir ~/Downloads \
    --output results/memgallery/semantic_final_evaluation
```

The design directory must contain the v2 quote-fix evaluator and its original
history-only design and training dependency. The Downloads directory must contain
both scored reward archives named in that design. No model calls are made.
Reconstruction uses numerical tolerances for floating-point values but requires
identical discrete allocation decisions, exact cache provenance and exact evidence.
The saved results are from the actual uploaded archive, not mock data.
This audit does not independently verify semantic entailment, annotation accuracy,
server identity, or external timestamps. It does not inspect the test split.

`proposed_test_protocol.md` is a proposed prospective evaluation plan, not an
executed test or a final locked test configuration.
