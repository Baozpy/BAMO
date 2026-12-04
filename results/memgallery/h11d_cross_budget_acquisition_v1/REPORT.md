# H11d.2 — Exact cross-budget acquisition sweep

| Images | Regime | Budget nodes | Segments | Candidates | Kernel calls | Seconds |
|---:|---|---:|---:|---:|---:|---:|
| 2 | unknown | 9 | 4 | 36 | 51 | 0.010408 |
| 3 | unknown | 27 | 4 | 162 | 75 | 0.020477 |
| 4 | unknown | 81 | 4 | 648 | 99 | 0.081859 |
| 5 | unknown | 243 | 4 | 2430 | 123 | 0.192869 |
| 6 | unknown | 729 | 4 | 8748 | 147 | 0.427658 |
| 7 | unknown | 2187 | 4 | 30618 | 171 | 1.131075 |
| 8 | unknown | 6561 | 4 | 104976 | 195 | 3.864866 |
| 2 | sparse_discrete | 9 | 5 | 35 | 82 | 0.028281 |
| 3 | sparse_discrete | 27 | 5 | 161 | 108 | 0.043676 |
| 4 | sparse_discrete | 81 | 8 | 644 | 427 | 0.347441 |
| 5 | sparse_discrete | 243 | 16 | 2418 | 2238 | 1.350172 |
| 2 | heterogeneous | 9 | 9 | 16 | 188 | 0.080412 |
| 3 | heterogeneous | 27 | 27 | 84 | 3374 | 3.231233 |

## Limits
- Exact one-step objective under original H11c discrete heuristic prior; not optimal multi-step acquisition.
- Full original action universe and tie order retained; interval classes are symmetry of bounds, not of hidden rewards.
- Four-count budget segments permit an exact one-cell row-class transition; cache eviction only adds recomputation.
- Safe pruning is for acquisition actions, not permanent allocation deletion; numerical margin 1e-8, not formal interval arithmetic.
- H9 trace replay is retrospective, not independent task evaluation; first-step dense timings are same-machine but not repeated latency benchmarks.
- Synthetic tests evaluate one acquisition step; all-unknown to m=8, sparse discrete to m=5, heterogeneous to m=3; not real large-episode scalability.
- Naive kernel evaluation count is logical candidate x four outcomes x positive-weight budgets, not actual dense batch invocations or FLOPs.
- Worst case all rows and transitions differ; no polynomial-in-image-count guarantee. Bounded caches limit entries, not total process RSS.
