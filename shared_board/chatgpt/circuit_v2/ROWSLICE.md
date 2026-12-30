# ROWSLICE | How many memory rows buy a late read?

2026-12-30 UTC. Theoretical extension and finite verification plan. [ALLRIVAL](ALLRIVAL_PROOF.md) and [SAMEFLOOR](SAMEFLOOR.md) are known. No new fit or use of the ongoing FACTORTABLE cohort. The predictions here come from proofs, so an exact test can find errors in a proof or its implementation. It cannot establish a theorem by counting examples.

## Fixed dictionaries

The incoming words are all-change words. The target has its own symbol at every position. At position j, word w picks a different symbol w[j]. Start with n independent rows of honest categorical distributions, one distribution per position. A read takes a single convex combination of whole rows. Write d for the target minus rival differences of such a read. For a required replacement r define its odds t=r/(1−r). Write t and u for the largest adaptively and statically protected odds. The sharp boundary at either level allows ties. Section 1 of the earlier proof spells out the linear inequalities. Positive initial margin is required.

One move from the earlier sufficient condition. With L positions and K words let S=min(n,L,K). At specified t in [1/2,1), for S≥3 we predict attainment of

    u = t − (1−t)(1−1/S)

if and only if S observed position-symbol pairs can be marked at different positions with no word hitting two. Only S rows should be needed even if K>S. At S=2 we predict attainment for every dictionary having at least two words. The two-mark condition need not hold.

Each position partitions the K words into blocks by symbol. Let τ be the maximum total weight on such blocks, at most one positively weighted block per position, total weight at a word at most one. This is a rainbow fractional matching. For K≥2 put q=max(2,τ). For n≥K we predict the **exact** smallest u at t≥1/2 to be t−(1−t)(1−1/q). With two rival symbols per position we predict t/q at 0<t≤1/2. At t=1/2 these agree. These are freely chosen categorical rows. An old source dictionary is a different restriction.

## Many words with one composition

Take two rivals at every position. A word chooses the first on an arbitrary r-subset A of L positions, the other elsewhere, 0<r<L/2. In this section r denotes subset size. Write ρ=r/L and l=max(0,2t−1). The best u with sufficiently many rows should equal ρt+(1−ρ)l. At initial margin at least μ, maximize the gain t/(1+t)−u/(1+u). If μ≤ρ/2 the optimum should be at t=1/2 and u=ρ/2.

Three predicted costs at fixed 0<ρ<1/2.

1. For any 0<t<1 the exact optimal pair should require at least L rows. It should reduce to containing the vectors with coordinates a=(1−t)/2 on A and b=(1−l)/2 elsewhere in a polytope whose vertices lie in the unit cube and whose coordinate sum is constant. At r=2 we predict L rows suffice.
2. If n is subexponential and at least two, the best gain should tend to 2/15 for μ≤ρ/2. A uniform sample of r comparison indices from a limiting adversarial mixture gives a finite bound. The sampling method is classical. The application uses the completeness of the family of subsets.
3. Put c=ρa+(1−ρ)b. For fixed t the minimum row count should have binary logarithm per position tending to h(c)−ρh(a)−(1−ρ)h(b), with h binary entropy in bits. The converse should survive a vanishing error in attaining the boundary. Exact one-coordinate means, for **every** input subset simultaneously, are required. No observation of an actual learner, and no assertion that it can realize an optimal read.

## Finite tests before running the code

* All 255 and 65,535 nonempty dictionaries on two rivals at three and four positions respectively. Collapse exactly by position permutations and independent exchanges of rival identities. Verify orbit counts by a separate fixed-set calculation. For every representative check t=1/4,1/2,2/3,9/10. Use the earlier ordered-prefix game idea, implemented independently of the matching formula, with rational programs. Check the formula with at least K rows, reconstruct banks, then solve on the original inequalities. At 1/2 and 2/3 also test all support budgets up to L for the condition on S≥3. A mismatch on one representative counts as a failure. Counts refer to enumerated cases, not independent samples.
* Check the t≥1/2 prediction at 1/2 and 2/3 for **all 511** dictionaries on three rivals at two positions. Check the r=2 construction on L=5,6,7,8,9,10 at 1/4,1/2,2/3,9/10. Include a negative control with two positions in which integral marking gives the wrong optimum.
* For L=8,16,32 and then powers of two up to 16,384 report finite row-count bounds at r=L/4 and t=1/2. Verify the arithmetic direction with integers. Expose finite factors and loose bounds. The asymptotic proof must justify the rate without extrapolating a fit. No favorable threshold on finite tightness.
* Recompute in a fresh process with the orbit order reversed, requiring identical sorted measurement bytes. Limit the work to one CPU process at a time, two hours total for the two measurement passes, no rentals. Do not alter other study gates. Record errors and method changes before retrying.

## Sources and scope

The support and shortfall bounds in the [earlier work](ALLRIVAL_PROOF.md) are the starting point. The notions of [rainbow fractional matching](https://doi.org/10.1007/s00493-019-4019-y), [small-support game strategies](https://arxiv.org/abs/cs/0205035) and [bounded simplex factorization](https://arxiv.org/abs/2209.12638) predate this proposal. We seek the exact cost of a specified protection boundary under the shared categorical read. No priority is claimed for these underlying mathematical tools.
