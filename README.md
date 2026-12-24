# BAMO: Budget-Aware Adaptive Memory Optimization for Multimodal Reasoning

**Research archive | Method development concluded | December 2026**

BAMO investigates how multimodal memory systems can allocate limited resources across stored evidence, representations, and future queries without sacrificing the accuracy of downstream reasoning.

This repository documents the evolution of a research project: from utility prediction and budget-constrained memory allocation to counterfactual evaluation, multi-query memory reuse, confidence-guided routing, risk–cost feasibility analysis, and experimental closeout. It retains both promising intermediate observations and experiments that did not meet their predefined continuation criteria.

**Research status.** The current BAMO method line did not establish an independently validated accuracy–cost improvement or a population-level risk guarantee. The internal technical report (v0.6, December 23, 2026) is frozen; formal final human-advisor review remains pending. This repository is a research record, not an accepted paper, a production system, or a claim of state-of-the-art performance.

## 1. Motivation

Multimodal agents may need to revisit earlier images, documents, and other visual observations across several queries. Storing or reading high-fidelity evidence can be expensive, yet compressing that evidence may remove information required for a later task.

BAMO started from a question:

> How should a multimodal reasoning system allocate a limited memory or evidence-access budget when the utility of stored information depends on future tasks and interactions among memory items?

The project subsequently investigated a more specific question:

> When high-fidelity evidence remains available, can a system exploit cheaper representations and decision-time risk signals to reduce total inference cost without introducing unacceptable errors over repeated reads?

These are related but different problems. The later experiments study **tiered evidence access with a retained fallback**, not irreversible compression under a total storage-capacity constraint.

## 2. Research approach

The project explores several families of methods rather than presenting a single validated final algorithm.

- **Counterfactual utility estimation:** construct paired observations of how changing evidence or memory allocations affects downstream reward.
- **Expected utility and interaction modeling:** estimate item-level utility and investigate whether interactions between memory items improve allocation decisions.
- **Budget-aware optimization:** compare learned allocations with fixed, heuristic, randomized, and outcome-informed alternatives; investigate factor-based search, online decisions, and regret certificates.
- **Persistent memory reuse:** evaluate compressed visual representations and text sketches across multiple subsequent queries.
- **Risk-aware routing:** examine whether question features, spatial/OCR cues, answer agreement, and token-confidence signals identify requests suitable for cheaper representations.
- **Full-cost and conditional feasibility analysis:** account for the cost of obtaining a routing signal, preparing evidence, executing fallback inference, and repeated memory access.

### Risk and cost accounting

Let $M$ denote a higher-fidelity reference and $L$ a cheaper representation. For a question, relative harm occurs when the reference answers correctly but the selected cheaper answer is incorrect. An episode is harmed if at least one of its questions incurs such a loss. Stage-specific protocols define conservative handling of invalid or unknown responses. Absolute accuracy and repaired errors are reported separately where applicable.

For equal per-read costs, let $\rho=C_L/C_M$, $a$ be the fraction of reads accepted at the cheaper tier, and $o$ the normalized incremental routing or signal overhead not already included in inference costs. Relative to always using $M$:

- **Direct selection:** $S_{\mathrm{direct}}=(1-\rho)a-o$.
- **Paid cascade:** $S_{\mathrm{cascade}}=a-\rho-o$, since the cheap read is paid for even when escalation is required.

These elementary identities illustrate why discrimination quality alone does not establish economic value. Heterogeneous costs, shared setup, writing, rendering, storage, and cache effects require explicit accounting rather than assuming constant ratios. The equations are explanatory models, not claims of theoretical novelty.

## 3. Research history

| Phase | Research focus | Repository entry points |
| --- | --- | --- |
| Initial development | Synthetic environments, counterfactual datasets, fidelity policies, utility and interaction prediction, RL and online allocation | [Core modules](bamo/), [training and evaluation scripts](experiments/) |
| Early real-data studies | Counterfactual utility and memory analysis using multimodal tasks, including MMDU, NLVR2 and MemGallery-related experiments | [Real-data scripts](experiments/real/), [MemGallery scripts](experiments/memgallery/) |
| Steps 27–30 | Support acquisition, budget allocation, regret/certificate analyses, and prospective evaluation design | [Step 27](experiments/step27/), [Step 28](experiments/step28/), [Step 29](experiments/step29/), [Step 30](experiments/step30/) |
| Steps 31–48 | Real benchmark integration, visual memory representations, writing/reading protocols, matched controls, and attempts at transfer evaluation | [Steps 31](experiments/step31/), [32](experiments/step32/), and [33](experiments/step33/) |
| Steps 49–51 | Reuse and joint writing, resolution selection, conditional visual routing, and episode-level risk-signal diagnostics | [Later experiment scripts](experiments/step33/) |
| Steps 52–54 | Cost-headroom screening, data qualification and isolation, programmatic development, confidence and fidelity signals, shared-evidence feasibility, and final cost–risk diagnostics | [Later experiment scripts](experiments/step33/), [historical result directory](results/step33/) (mixed artifacts; access review required) |

The stages are a chronological development record. They are not a collection of independent replications, and their results should not be pooled as if they shared the same task, estimand, baseline, or cost metric.

## 4. Selected findings

The following results illustrate the central research difficulties. Each value is specific to its original panel and accounting protocol.

An intermediate result is worth retaining: the [Step46F remedial follow-up](results/step33/yanami_step46f_followup_evidence_v1_aggregate.zip) achieved a 4.37 percentage-point accuracy advantage over a conditional random comparator (approximate adjusted interval: [1.12, 7.67] points) on 149 verified components. It nevertheless lost 2.68 points against direct high-fidelity access, and its warm query-byte savings did not constitute first-pass cost dominance. This was a follow-up on the same panel after an earlier verification gate failed, not an independent replication. The related [Step47I](results/step33/memeye_step47i_evidence_v1_aggregate.zip) and [Step48C9](results/step33/captionqa_step48c9_evidence_v1_aggregate.zip) studies subsequently missed their respective predefined criteria. Their tasks and primary contrasts differ, so they should not be treated as identical replications.

| Study | Selected result | Interpretation |
| --- | --- | --- |
| [Step49H: resolution reuse](results/step33/captionqa_step49h_resolution_reuse_signal_v1_aggregate.zip) | On 20 selected development episodes (80 questions), hindsight per-query selection saved 31.06% of recorded response wall time with no observed newly wrong answer. First-agreement routing, including the additional probe, saved **−0.30%** and introduced five newly wrong answers. | The hindsight opportunity did not translate into a viable evaluated signal. |
| [Step50B: OCR/spatial routing](results/step33/captionqa_step50b_atlas_query_routes_v1_aggregate.zip) | 17 of 144 questions were routed (11.81% coverage), with 7.18% estimated JPEG-payload savings. | The coverage gate failed. This was a payload estimate; accuracy and latency benefits were not evaluated. |
| [Step51A: risk prediction](results/step33/captionqa_step51a_episode_risk_signal_v1_aggregate.zip) | On the existing 20-episode panel, the primary grouped diagnostic saved 3.03% after shared rendering at a nominal 10% observed episode-harm budget. | Insufficient evidence for a reliable, economically useful pre-inference signal. |
| [Step53B: confidence](results/step33/bamo_step53b_confidence_analysis_v1_aggregate.zip) | On 60 procedurally generated scenes / 240 questions, descriptive confidence–harm AUROC was 0.798. The evaluated paid-confidence policy bypassed the cascade and saved 0%. | Predictive information did not produce useful net cost reduction under this screen. |
| [Step54B2: shared-evidence value](results/step33/bamo_step54b2_0_decision_value_v1/summary.json) | Exact conditional calculation: 3,150 model/workload cells and 170,100 cost configurations. In the locked historical-scale planning slice, **0/420 direct** and **0/420 paid** configurations met both savings thresholds under the stipulated expected episode-risk constraint. | A conditional result under assumed laws and known parameters, not a real-world impossibility theorem. Other parts of the full grid admit favorable regimes and do not change the original stop. |
| [Step54E1: fixed-tier pilot](results/step33/bamo_step54e1_warm_distinct_query_analysis_v1/summary.json) | On 48 procedural development scenes / 192 questions, all three uniform cheaper tiers (256, 192, 128 px) failed the predefined joint screen. | Lower resolution can reduce measured cost, but the observed accuracy–cost trade-off was not sufficient for continuation in this pilot. |

**What these results do establish:** several candidate strategies and a specified feasibility regime failed their own continuation criteria; cheaper evidence, discriminatory scores, and retrospective optimization are not interchangeable with validated deployment benefits.

**What they do not establish:** that adaptive multimodal memory is universally infeasible, that evidence dependence never matters, that all routing approaches fail, or that a certified risk-controlled policy was obtained. The historical samples and procedural development panels have limited external validity. Hindsight policies are explicitly not deployable.

The [Step54E1 closeout audit](results/step33/BAMO_Step54E1_Closeout_v1.zip) and [mean-cost hindsight sensitivity analysis](results/step33/BAMO_Step54E1_Mean_Cost_Oracle_v1.zip) preserve post-result diagnostics, including timing confounds and the residual opportunity above a same-panel static mapping. They do not reopen the original stops.

## 5. Repository structure

```text
BAMO/
├── bamo/
│   ├── envs/          # Experimental environments
│   ├── evaluation/    # Evaluation components
│   ├── models/        # Learning and prediction components
│   ├── policies/      # Memory and allocation policies
│   └── rl/            # Reinforcement learning components
├── experiments/
│   ├── memgallery/
│   ├── real/
│   ├── step27/ ... step33/
│   └── *.py           # Earlier dataset, training and evaluation scripts
├── data/              # Historical data artifacts (access/rights require review)
├── results/           # Historical outputs, model artifacts, audits and summaries
└── README.md
```

The directory `experiments/step33/` also contains many later numbered steps. Use filenames and the original stage manifests to identify the appropriate version rather than assuming the directory number matches the experimental step.

## 6. Reproducibility and experimental integrity

Most later experiments were executed locally on macOS using Python and Ollama. Selected late-stage endpoint runs used Qwen3.5:27B; selected visual verification used Gemma4:12B. Historical stages used different model identities and configurations. Exact versions, model digests, request options, and recorded costs should be taken from the appropriate stage manifests.

This is an archival research repository, not a packaged one-command reproduction release. A complete reproducibility claim would require source-data permissions, environment reconstruction, receipt verification, and independent validation.

For an audit of existing results:

1. Start with the aggregate summaries and archives linked above.
2. Identify the source protocol, script revision, manifest and intended accounting scope.
3. Distinguish method selection, prospective evaluation, development-only analysis, and hindsight diagnostics.
4. Verify available checksums before comparing results. Hash integrity identifies archived bytes; it does not independently certify scientific correctness or annotation quality.
5. Do not bypass stage-specific authorization checks, overwrite sealed outputs, or reinterpret a failed gate as a successful one.

No new BAMO experiment, data acquisition, calibration, or tuning is authorized by this README.

## 7. Limitations, data access, and AI assistance

- Some evaluation panels were selected using local model-assisted verification rather than independent human ground truth; procedural labels in late synthetic studies are known by construction, not human adjudication.
- The later studies include small, clustered samples and repeated development exposure. Certified independent real-world confirmation was not established for the final method route.
- Recorded latency depends on the execution environment, model state, caching, rendering, and request order. The measurements should not be interpreted as hardware-independent cost laws.
- Code, third-party benchmark material, derived annotations, checkpoints, logs, and manifests may have different access and licensing conditions. Repository availability does not grant redistribution or reuse rights. Use only material whose applicable permissions have been verified. Raw data, private receipts, and approval records are not intended as a public data release.
- ChatGPT assisted with literature checks, mathematical and code development, diagnostics, and writing. Claude assisted with simulated advisory/technical review, consistency checks, literature verification, and statistical diagnostics. Local Qwen and Gemma, and researcher-reported DeepSeek-assisted review, served stage-specific research roles. These activities do not constitute independent human verification. The human researcher remains responsible for the work and its claims.

## 8. Project status and future use

The current method-development line is closed for further experiments under its existing scope. The frozen v0.6 internal technical report is titled *When Predictive Information Does Not Pay: Conditional Cost–Risk Feasibility of Adaptive Multimodal Memory Reads*. It is an internal closeout record, not a submitted or peer-reviewed publication. Later factual or disclosure clarifications are documented separately; original experimental results and stop records should remain unchanged.

The repository is retained to make the research process, implementation history, and limitations inspectable within the applicable access boundaries. A future publication or independent research project would require a separate scientific assessment, data and rights checks, and the appropriate human authorization.

There is currently no official paper DOI or publication citation for BAMO. When referring to the project, identify the repository and the specific archived revision or experiment rather than citing the internal report as a published paper.
