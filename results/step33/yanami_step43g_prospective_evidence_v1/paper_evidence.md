# BAMO Step43 prospective evidence (aggregate-only)

**Primary hypothesis: NOT SUPPORTED.** The original criterion required strict positive lower endpoints for BOTH accuracy gain and cumulative logical byte saving, plus at least 90 complete components.

100 components, 200 model-assisted authored/verified visual questions; 799 distinct endpoint generation attempts, 800 logical outcomes. No attrition. No new inference in policy analysis or this audit.

## Primary fixed comparison, lowest cap
BASE→L: 185/200 vs direct L else BASE: 189/200. Accuracy gap -2.00 pp (component percentile bootstrap 95% interval -4.50 to +0.00 pp). Cumulative logical request bytes 1,076,800 vs 1,551,184; saving 30.58% (95% interval 24.03% to 36.75%). Replayed requests 241 vs 200.
No superiority, non-inferiority, or all-cost dominance claim. No threshold retuning on this panel.

## Secondary high-cap comparison
BASE→M: 194/200 vs direct M else BASE: 199/200; -2.50 pp; 67.05% cumulative logical request byte saving; 244 versus 200 requests. Descriptive predeclared secondary, not a replacement primary.

## Semantic sketch endpoint
Unrestricted D: 101/200 and S (including one D alias): 150/200. Difference +24.50 pp; logical byte increase 13.76%. Paired status cross-table preserved. Writer acquisition is not included in request-memory bytes.

## Frozen policy table
| Cap index | Policy | Correct / 200 | Logical bytes | Serialized bytes | Requests | Fallbacks |
|---:|---|---:|---:|---:|---:|---:|
| 0 | D_only | 101 | 649,356 | 917,167 | 200 | 0 |
| 0 | BASE_only | 150 | 738,690 | 1,008,046 | 200 | 0 |
| 0 | direct_L_else_BASE | 189 | 1,551,184 | 2,121,570 | 200 | 0 |
| 0 | direct_M_else_BASE | 150 | 752,747 | 1,026,954 | 200 | 0 |
| 0 | BASE_then_L | 185 | 1,076,800 | 1,469,680 | 241 | 41 |
| 0 | BASE_then_M | 150 | 738,690 | 1,008,046 | 200 | 0 |
| 1 | D_only | 101 | 649,356 | 917,167 | 200 | 0 |
| 1 | BASE_only | 150 | 738,690 | 1,008,046 | 200 | 0 |
| 1 | direct_L_else_BASE | 193 | 1,593,230 | 2,178,927 | 200 | 0 |
| 1 | direct_M_else_BASE | 157 | 1,372,682 | 1,858,807 | 200 | 0 |
| 1 | BASE_then_L | 189 | 1,108,466 | 1,514,157 | 245 | 45 |
| 1 | BASE_then_M | 157 | 897,033 | 1,220,669 | 207 | 7 |
| 2 | D_only | 101 | 649,356 | 917,167 | 200 | 0 |
| 2 | BASE_only | 150 | 738,690 | 1,008,046 | 200 | 0 |
| 2 | direct_L_else_BASE | 193 | 1,593,230 | 2,178,927 | 200 | 0 |
| 2 | direct_M_else_BASE | 199 | 8,497,561 | 11,384,378 | 200 | 0 |
| 2 | BASE_then_L | 189 | 1,108,466 | 1,514,157 | 245 | 45 |
| 2 | BASE_then_M | 194 | 2,799,663 | 3,768,372 | 244 | 44 |

## Conditional fallback control
Uniform subsets match fallback counts within scenario × historical-image count × initial BASE representation strata. All feasible initial outcomes are eligible. This is an exact conditional expectation, not a byte-matched test or a population p-value.
| Cap | Pixel | Actual correct | Uniform expected correct | Actual-minus-expected pp | Actual bytes | Expected bytes |
|---:|---|---:|---:|---:|---:|---:|
| 0 | L | 185 | 162.238 | +11.381 | 1,076,800 | 1059755.92 |
| 0 | M | 150 | 150.000 | +0.000 | 738,690 | 738690.00 |
| 1 | L | 189 | 163.721 | +12.639 | 1,108,466 | 1089752.28 |
| 1 | M | 157 | 152.125 | +2.438 | 897,033 | 898319.50 |
| 2 | L | 189 | 163.721 | +12.639 | 1,108,466 | 1089752.28 |
| 2 | M | 194 | 164.379 | +14.811 | 2,799,663 | 2570147.28 |

## Limitations and wording boundary
- The selected target identity is provided by construction, not learned retrieval. This is a fixed prospective panel disjoint from prior Step33 preflight components based on exact identity checks; complete prior exposure and semantic independence are not certified.
- New visual questions and verification are model-assisted, not independent human gold or official benchmark QA.
- Endpoint-score replay is not a live sequential system trial. The initial BASE and every reached pixel request each fit their own cap; cumulative cost may exceed that cap.
- Logical bytes and serialized request bytes are not tokens, memory-resident storage, latency, GPU usage or energy. Request count rises for the main comparison. Upfront sketch writer acquisition is excluded.
- Bootstrap is approximate component resampling. No risk guarantee, calibrated error bound, formal non-inferiority test, or cross-model generalization claim.
- Failure diagnosis is post-hoc and descriptive only. No new policy may be tuned on this prospective panel and then relabeled as confirmatory.

Source Step43F manifest: 7040118c84a9d6a80dace4d64c5e6652b529fe6956891f45bed60c45cafd5d4e
Source Step43E run manifest: d708ba3bb098fefc9e4cc9d49c7b875160d6b2c19304239128d46199fa736886
Source frozen design manifest: c39700c6119ded7f550addeed9aa7ded5d340de5d1c05ce890bdf6cff91884ef
