# SLICESHIFT | Rounding the two levels without paying for their denominators

Proof for [the fixed test plan](SLICESHIFT.md). The construction is for a point with r entries a and L−r entries b, 0<a<b<1. Write ρ=r/L, c=ρa+(1−ρ)b. The admissible polytope is the section of the unit cube of sum Lc. The minimum number of generating points whose hull contains all the indicated permutations is N. All constants in the order estimates may depend on a positive lower bound on ρ, 1−ρ, a, 1−b and b−a. These quantities may vary with L subject to this restriction.

## 1. A sign bound without arithmetic assumptions

Choose a uniform k-subset of n real numbers with mean zero, 0<k<n. Denote its sum by S. Write B for the sum of the squared numbers, E for the sum of fourth powers, and pᵢ for the probability that i prescribed distinct sites all occur in the subset, set to zero if i>min(n,k). For n≥2,

    Var S = (p₁−p₂)B ≥ (k/n)(1−k/n) B,
    E[S⁴] = p₁E −4p₂E + 3p₂(B²−E) + 6p₃(2E−B²) + p₄(3B²−6E) ≤ 19B².

In the fourth power collect terms with one index, a triple and a singleton, two pairs, one pair plus two singletons and four different indices. For the one-pair sum fix the index of the pair. The sum of ordered products on two other indices is twice the square at the fixed index minus B, by centering. For the all-distinct sum use that the fourth power of the full sum is zero. Since 0≤E≤B², keeping the positive contributions gives the stated bound. The symbol E in E[S⁴] denotes expectation there only.

For two such samples from separate blocks, taken independently, let T be the sum of their centered scores and B the combined sum of squares. Set v=min(p(1−p),q(1−q)) for the two sampling fractions p,q. Then Var T≥vB and E[T⁴]≤19B². The cross term is six times the product of the variances, each bounded by its block sum of squares. If T vanishes identically the desired nonnegative event is certain. Otherwise interpolation gives E|T|≥(E[T²])^(3/2)/(E[T⁴])^(1/2). Since E[max(T,0)]=E|T|/2, Cauchy–Schwarz yields

    P(T≥0) ≥ v²/76.

This coarse constant is sufficient. Related work on nonnegative sums includes [Wen and Lv](https://arxiv.org/abs/2612.12625). We do not need the extremal value in the nonnegative subset-sum problem.

## 2. Two rounded overlap problems

Let m=floor(Lc), c'=m/L. For k satisfying 0<k/r<(m−k)/(L−r)<1 write

    π(k) = binom(r,k) binom(L−r,m−k) / binom(L,m).

The following bounds use different k. For a finite case outside the displayed range we leave that side inapplicable and use the elementary bounds L≤N≤binom(L,r) from [the affine dimension and direct constructions](ROWSLICE_PROOF.md). All sufficiently large cases under the interior hypothesis are applicable.

**Lower.** Use k₊=ceil(ra). Every generating point can be decreased coordinatewise to a point of sum m. For every target, some original generator has sum on its marked set at most ra, so the same generator after decreasing has sum there at most k₊. The convex majorant argument of [SLICECAP](SLICECAP.md) applies to the decreased points. With X the overlap of a fixed m-set with a uniform r-set,

    N ≥ 1/E[max(0,k₊+1−X)] ≥ (1−z)²/π(k₊),

where z is the ratio of the odds of k₊/r to the odds of (m−k₊)/(L−r). Only the covering of this scalar inequality is required for the decreased points. Their hull need not represent the original targets.

**Upper.** Use

    ω = (1−c)/(1−c'),     k₋=floor(r(1−(1−a)/ω)),
    p=k₋/r,              q=(m−k₋)/(L−r).

Sample uniform binary rows of weight m. At one target, conditional on k₋ hits in the marked block, choose independent uniform subsets within the two blocks with their specified sizes. Their indicator vector has the two-level mean p,q. For any halfspace containing that mean, center the normal coefficients separately within each block. The centered scores are exactly in §1, since the counts in the blocks are fixed. Thus its unconditional mass is at least π(k₋)v²/76. The hull probability theorem of [Hayakawa, Lyons and Oberhauser, Theorem 14](https://doi.org/10.1007/s00440-022-01186-1) and the union bound over fewer than 2^L choices give simultaneous exact containment with at most

    ceil(228 L/(π(k₋) v²))

rows at sum m.

Apply y↦1−ω(1−y) to every coordinate of every sampled row. This sends the sum to Lc and the smaller target coordinate to a'=1−ω(1−p)≤a. Finally apply y↦c+γ(y−c) with γ=(c−a)/(c−a'). Both maps take the entire unit interval into itself since 0<ω,γ≤1. The last sum remains Lc and the first block has mean a in the transformed combination. The second level must then equal b. Both transformations are affine and common to all positions, rows and permutations, so they preserve every required convex combination simultaneously.

## 3. Uniform logarithmic correction

For both overlaps the block fractions differ from a,b by O(1/L), because the denominator L−r is a fixed positive fraction of L and 1−c stays positive. Thus v and 1−z are eventually bounded below by constants independent of L. By Stirling's formula, each π has order

    L^(−1/2) 2^(−L J),      J=h(c)−ρ h(a)−(1−ρ)h(b).

Specifically the ratio of the two binomial prefactors to the third is of order L^(−1/2), with uniform constants on interior intervals. Replacing any rounded frequency by its original value changes the entropy exponent by O(1) since h has bounded derivative there. Hence

    LJ + (log₂ L)/2 − O(1) ≤ log₂ N ≤ LJ + 3(log₂ L)/2 + O(1).

The result retains the row-count restriction of exact containment. It does not sharpen the near-boundary converse beyond its exponent. For fixed rational levels the original aligned construction generally gives a better numerical upper constant. The underlying law counts rows, not bytes, inference operations or learned success.
