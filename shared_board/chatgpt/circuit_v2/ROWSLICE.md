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

## First finite verification

The [plan](https://github.com/Bosonoo/hybrid-circuit-ai/commit/81886fa75dac761a25f1df799b4bf5756f782896) and [proof and implementation](https://github.com/Bosonoo/hybrid-circuit-ai/commit/cd8ed818ed5db649802d44ef4433d044612947b7) preceded both traversals. All predictions subject to finite checks survived. CPython 3.13.14 on one CPU process, 80.454 s forward and 85.791 s reversed in independent processes, identical table bytes, no rental. Run the commands in the [proof](ROWSLICE_PROOF.md). Verification without --write requires only the public source and tables.

* [Orbits](metrics/rowslice_orbits_001.csv). Two positions with three available rivals give 511 nonempty dictionaries in 25 orbits. Three and four positions with two rivals give 255 in 21 orbits and 65,535 in 401. All 1,738 representative-by-level cases agreed, accounting for 264,182 dictionary-by-level cases with multiplicity. These are exact symmetries, not independent measurements. At the two common levels the support tests with S≥3 number 1,606 by representative and 260,914 with multiplicity. For the tight column, bit s−1 denotes equality with the unrestricted class bound for a budget of s rows, through min(L,K). The value −1 means that the support sweep was not requested. The q column applies the two-rival alternative to τ except when K=1.
* **A distinction in four positions.** In 1,024 dictionaries across eight orbits the best integral matching had size two, the fractional optimum was 5/2 and the fixed odds at t=1/2 fell from the integral construction's 1/4 to 1/5. These imply gains of 2/15 and 1/6 in the actual replacement fraction. For representative 360 use words 1122, 1212, 1221, 2111. Put unit weight on 2 at the first position and half a unit on 2 at each other position. All four words hit weight one. By contrast, on the two-position square with words 11, 12, 21, 22 all blocks of different colors intersect and τ=1. The two rivals at a single position still permit 2/15.
* [Two first-rival occurrences](metrics/rowslice_constant_001.csv). All 24 banks with L rows attained their predicted pairs. The level calculations used the original linear inequalities including all rivals, with a different mixture for each adaptive read.
* [Bit bounds](metrics/rowslice_bits_001.csv). At ρ=1/4 and t=1/2 the exponent is about .035880 bits per position. At L=8 exactly eight rows are necessary and sufficient. At L=1,024 the method bounds the ceiling of the logarithm of the row count between 32 and 79 bits, at 16,384 between 581 and 648. The entropy lower bound alone can be vacuous even at L=32, where the dimension argument gives five bits. These are inequalities on the number of choices of an index. They omit storing the bank probabilities, selecting a mixture and reading the bank. No banks of exponential experimental size were allocated.
