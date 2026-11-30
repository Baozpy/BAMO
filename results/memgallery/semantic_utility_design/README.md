# BAMO Step 26C.6: History-only semantic utility

This is a fixed development experiment, not an independent test. The earlier validation results were already inspected. The test split is not used.

## Locked protocol
- 5 training sessions (5 scenarios), 5 validation sessions (4 scenarios).
- 92 training allocations / 552 scored cells; 86 validation allocations / 378 scored cells.
- 10 history-only Ollama chat calls, Qwen3.5:27B with the original model digest, temperature 0, seed 2026, context 8192, maximum output 4096, thinking disabled. This extraction protocol is different from the earlier reward inference protocol; extraction latency and tokens are extra overhead.
- Each response contains 6–12 concrete claims (8–12 requested), each with 1–3 exact quotes from identified historic rounds and roles. Quotes are checked literally, not for semantic entailment; forecast relevance and distinctness beyond exact duplicates are not guaranteed. Invalid outputs fail closed, without automatic retries.
- The primary candidate is zero-reward-supervision semantic coverage at budgets below full-text cost, otherwise the locked lexical baseline. Equal weights, all cited blocks required. A tie preserves the baseline if possible; otherwise lexical coverage, then cheaper allocation, then allocation string.
- Secondary candidate: original Unary features plus complete coverage, fractional support coverage and complete multi-block unit coverage, Ridge alpha 0.1. Train via LOSO and fit all five train scenarios for validation. No target reward or future query features. Use the same high-budget lexical policy. These candidates are fixed before actual extraction. Do not select among them based on validation results and call it a new independent test.
- Primary metric: scenario-macro byte-weighted regret over [0, full memory cost]. Secondary: breakpoint macro regret, low-budget regret, low-budget byte-weighted regret, paired wins/ties/losses. All, exclude-flagged and fixed-primary-exclude-flagged scoring; existing scores unchanged. Observed oracle is restricted to the existing sparse allocations.

## Run
From the extracted directory, or pass its script path from the BAMO project root:

```bash
python evaluate_memgallery_semantic_utility.py --stage plan
python evaluate_memgallery_semantic_utility.py --stage self-test
python evaluate_memgallery_semantic_utility.py --stage extract
python evaluate_memgallery_semantic_utility.py --stage evaluate
```

Defaults: scored ZIPs in `~/Downloads`, output `results/memgallery/semantic_utility` relative to current directory. Use `--input-dir` and `--output` to override. The self-test uses mock evidence and existing real rewards, and reports mock semantic metrics only for execution checks; they are not research results. Actual extraction must use the original Ollama model. `--stage evaluate` requires complete, validated non-mock evidence. No new answer/reward generation.

## Output
- `extraction_config.json`, `evidence_cache/*.json` (raw responses, validated evidence, elapsed seconds, request digests)
- `semantic_policy_plan.json` (locked before reading validation reward archive)
- `evidence_review.csv`, `evaluation/combined_summary.csv`, per-split/scoring summary, episode summary and decisions.

Rebuild the history-only JSON with `python build_design.py --input-dir ~/Downloads` if desired; the supplied design is already generated from the source archives. No actual future evaluation questions, references, clue rounds, scores or test observations are included in this design. Prior validation scores are used only during offline evaluation.
