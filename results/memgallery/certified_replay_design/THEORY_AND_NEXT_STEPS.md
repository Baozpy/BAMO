# Theory and prospective research design

## Finite-probe objective and certificate

Let A_B be the feasible allocation set for storage budget B. Let R[a,q] in [0,1] denote a fixed reward for a finite probe q, and p0 be uniform. Define the contamination set P_rho = {(1-rho)p0 + rho s : s is a distribution on the probe set}. For deterministic allocation a,

r_B(a;R) = max_{b in A_B} [(1-rho) mean_q(R[b,q]-R[a,q]) + rho max_q(R[b,q]-R[a,q])].

This is the maximum, over the contamination set, of regret against the best feasible allocation for the same task distribution. The identity follows by swapping the two finite suprema and maximizing a linear functional over a simplex. It is a standard robust-regret construction, not a novelty claim.

After partial acquisition, each cell has an interval [L,H]. For each comparison b != a, compute its upper contrast using H[b]-L[a] and lower contrast using L[b]-H[a]. Self-contrasts are exactly zero. Apply the same contamination functional and take the maximum over competitors. For fixed a these are tight arm-wise bounds over independent cell intervals: the upper endpoint is attained by placing the selected row at its lower endpoints and every competing row at upper endpoints; the lower endpoint reverses these assignments. This does not imply the minimum of the lower bounds is a tight lower bound on the robust optimum.

Let U_B(a) and L_B(a) be those arm-wise bounds, let a_t minimize U_B, and let G_B = min_a U_B(a) - min_a L_B(a). Then for every reward matrix in the interval box,

0 <= r_B(a_t;R) - min_a r_B(a;R) <= G_B.

Proof: r_B(a_t;R) <= min_a U_B(a) while min_a r_B(a;R) >= min_a L_B(a). The interval box shrinks after each exact acquisition, so the upper minimum cannot increase and the lower minimum cannot decrease. Hence G_B is nonincreasing. Complete acquisition gives G_B=0. Summing with fixed nonnegative normalized byte-interval weights gives the multi-budget average certificate. Pointwise statements hold even at the last breakpoint, which has zero integration weight. This does not certify performance on queries outside the probe pool.

## Shared-budget acquisition

A cell can affect many nested feasible allocation sets. The implemented rule accumulates the weights of active adversarial comparisons in the upper and lower certificates across budget intervals. For each comparison, the adversarial distribution is the mixture of the uniform probe distribution and the uniform distribution over tied worst-case probe indices. Accumulate this probability mass for both compared allocation rows, average over tied comparisons, multiply by cell interval width and choose the unobserved cell with largest score. The lower term also averages over all tied optimistic minimizers. All acquisitions have unit cost in the replay. A cost-normalized extension is prospective, not implemented. This is a witness heuristic, not the exact marginal reduction of the certificate.

The prototype demonstrates finite-pool data acquisition efficiency. Existing minimax-regret elicitation, robust optimization, and predictive compression methods overlap with important ingredients. An ICML-level novelty claim requires a systematic comparison and a new substantive theorem or algorithm beyond those ingredients.

## Why a transfer assumption is essential

Let d_ba(q)=R(b,q)-R(a,q). Suppose a real future task distribution P admits Q in the probe ambiguity set such that sup_{a,b in A_B}|E_P d_ba - E_Q d_ba| <= delta_B. Then the true nominal regret of a_t is bounded by U_B(a_t) + delta_B. This is immediate from the uniform contrast discrepancy and the definition of the robust upper bound. Without such an assumption, unknown tasks can put all probability on a query absent from the probe set. The finite-pool certificate can be zero while real regret is large.

For robust-optimality comparisons, a sufficient stronger condition is a two-sided uniform discrepancy of the support functions of the real and proxy ambiguity sets for all allocation reward contrasts, at most delta_B. Under that condition the excess robust regret of the proxy policy in the real ambiguity set is at most G_B+2 delta_B. Neither discrepancy is calibrated or observed at deployment in this prototype.

A baseline-safety variant is also possible. For a!=a_b, compute the worst-case proxy gain lower bound from L[a]-H[a_b]. If that lower bound is greater than a justified contrast discrepancy allowance delta_B, the expected real gain over baseline is positive under the stated transfer assumption. For a=a_b the gain is exactly zero. This condition is not a distribution-free guarantee, and the gate is not implemented here.

## Prospective algorithm and experiments

1. Generate a finite set of proxy questions, evidence references and scoring keys using history only, before eviction. Do not expose real evaluation questions, references, categories or rewards to the generator or selector. Separate redundant evidence alternatives (OR) from genuinely joint requirements (AND). Audit the probes and count generation, answer, scoring and storage costs.
2. Apply the shared-budget certificate-guided acquisition rule on the proxy reward table. Estimate an explicit transfer discrepancy from disjoint calibration data, or state and test the assumptions under which it is bounded. An uncalibrated radius or an empirical discrepancy must not be presented as a high-confidence guarantee.
3. Compare predictive compression, ordinary minimax-regret elicitation, equal-cost random and balanced probes, cost/exposure heuristics, history-only lexical/cost baselines, and nominal vs robust proxy objectives. Use a fixed test protocol, matched memory and computation budgets, and multiple answer models. Report failure cases, scenario-level uncertainty and budget-curve dependence.
4. Extend beyond three text blocks and the sparse image candidate family only after confirming a useful effect under a genuinely independent probe-generation/evaluation separation. Scalability and richer uncertainty structures remain research problems.
5. Keep the existing Step 26D test archive untouched while changing the method. If the original protocol is executed, report its already locked oracle and baseline analysis as such; any new algorithm evaluation needs its own prospectively locked protocol and genuinely held-out data.

Relevant work to compare carefully:
- Mastin, Jaillet and Chin. Randomized Minmax Regret for Combinatorial Optimization Under Uncertainty. https://arxiv.org/abs/1401.7043
- Regan and Boutilier. Regret-based Reward Elicitation for Markov Decision Processes. https://proceedings.mlr.press/r7/regan09a.html
- Constraint-based optimization and utility elicitation using the minimax decision criterion. https://www.sciencedirect.com/science/article/pii/S0004370206000245
- WhenLoss: Diagnosing Write and Retrieval Bottlenecks in Long-Context Memory Systems (Expected Predictive Compression). https://arxiv.org/abs/2605.24579
- What to Keep, What to Forget: A Rate--Distortion View of Memory Compaction in LLMs and Agents. https://arxiv.org/abs/2607.08032
