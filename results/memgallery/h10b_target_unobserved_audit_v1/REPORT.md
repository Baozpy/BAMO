# H10b-B1 — Target-unobserved allocation oracle audit

- Status: `audit_complete`
- H9 development only; no model calls.
- Decision time: after complete observed history; future probe and target unavailable.

## Primary: reward lower endpoints, target-uniform weights

| Subset | Episodes | Conflict nodes | Certain conflict nodes | Hidden-target gap AUC | Minimax regret AUC | Interval minimax AUC |
|---|---:|---:|---:|---:|---:|---|
| all | 5 | 11/63 | 11 | 0.065061 | 0.194405 | [0.194405, 0.252423] |
| multi_target | 3 | 11/27 | 11 | 0.108435 | 0.324009 | [0.324009, 0.420705] |

## Coverage

| Episode | Probes | Covered / all targets | Missing targets |
|---|---:|---:|---|
| h9ep01 | 4 | 2/2 | none |
| h9ep02 | 2 | 1/3 | i001;i002 |
| h9ep03 | 3 | 2/2 | none |
| h9ep04 | 1 | 1/2 | i002 |
| h9ep05 | 3 | 2/2 | none |

## Limitations

- Five episodes only; budgets/cells are nested conditions, not independent samples.
- Target/probe uniform weights are diagnostic conventions, not calibrated task probabilities.
- Three of eleven image targets have no accepted probes; single-target episodes do not establish lack of conflict.
- Pointwise lower-label analysis treats lower endpoints as a reward table; it is not itself a rigorous regret lower bound. Separate interval results bound the finite-pool minimax optimum.
- H9 generated visual probes are not actual future user tasks; no transfer claim.
- Byte-normalized AUC integrates left-constant regret over the per-episode D-all to M-all storage span.
