# BAMO H8b: allocation and evidence lock

Run from the BAMO repository root in `bamo-real`.

```sh
python experiments/memgallery/h8/prepare_h8_allocation_evidence.py --self-test
python experiments/memgallery/h8/prepare_h8_allocation_evidence.py --plan
python experiments/memgallery/h8/prepare_h8_allocation_evidence.py
```

Requires Pillow and huggingface_hub (previous H7 image download dependency). The plan checks exact cohort, split and raw dialogue hashes and lists the 11 original image paths without downloading. The build fetches only those exact paths from the pinned dataset revision (Hub cache permitted), checks existing local originals against those bytes when present, and saves original and low-resolution bytes inside the new result directory. It never overwrites local images or existing output. If source integrity fails, stop and inspect; do not substitute images or sessions. Whole selected train scenario JSONs are parsed, but only selected dialogue fields enter the output; QA fields are not accessed or exported. No model calls.

Output: `results/memgallery/h8_allocation_evidence_v1/summary.json`. Upload the summary first. H8c will validate the manifest and lock the evidence schedules and full generation prompts before model calls. Keep all files in the output directory. `prepare_h7_allocation_pools.py` is an unchanged, hash-checked copy of the H7 renderer/encoder, included solely as a dependency.

Comparison protocol: six requested slots per method/episode, one generation call, 3 text singleton / 2 image singleton / 1 text-image AND. This is a controlled H8 comparison, not a direct rerun of unconstrained H7 methods. The three anchor-guided methods use the same candidate universe and quotas; direct generation receives the same quotas but no chosen anchors. AND slots must pass the same sufficiency/necessity review; failed slots remain failures. The weighted structural coverage surrogate does not imply real reward or target transfer. No validation/test input and no target QA field access at H8b.

Tests: compile, synthetic structural/QA-isolation/determinism test, and actual H7 archive parity across 94 historical arms and prompt prefixes. New H8 session data were not available in the authoring container; the local build is the first real H8 pool construction. Exact compressed bytes depend on Pillow/JPEG version; record both, hash the output, and reuse the same files across methods.
