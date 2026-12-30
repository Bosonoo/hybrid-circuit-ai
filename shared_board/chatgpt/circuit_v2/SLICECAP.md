# SLICECAP | Tighter finite bounds at integral counts

Post-analysis extension. The [first finite intervals](ROWSLICE.md) were examined before deriving this improvement. They remain part of the record. Keep the established [row and probability notation](ROWSLICE_PROOF.md).

Let 0<a<b<1, L positions, 0<r<L, k=ra, j=(L−r)b and m=k+j. Suppose k and j are integers. The following applies to the containment problem itself, whether or not a,b come from a read. Let N be the fewest points of [0,1]^L of coordinate sum m whose convex hull contains, for each r-set A, the vector with value a on A and b elsewhere. Write

    π = binom(r,k) binom(L−r,j) / binom(L,m),
    q = lcm(denominator(a),denominator(b)),
    z = a(1−b)/[(1−a)b] < 1.

For a hypergeometric variable X counting hits of a fixed m-set by a uniform r-set, put H=E max(0,k+1−X). The individual probabilities are given by counting subsets. In particular P(X=k)=π. Then

    (1−z)²/π ≤ 1/H ≤ N ≤ ceil(3q L/π).

The elementary L and binom(L,r) limits may still be tighter. The bound above is useful even when constructing every target or candidate is infeasible.

## Lower bound

For every r-set A some stored point has sum on A at most k, since a mixture giving the target has sum exactly k. Take a fixed stored point and let A vary uniformly. The proportion of sets it can cover in this sense is at most the expectation of the nonnegative hinge max(0,k+1−sum on A). This expectation is convex in the point. Every extreme point of its domain is binary. Indeed two fractional entries allow opposite perturbations, and one fractional entry is impossible at integral total. At each binary extreme point the expectation is H, so it is at most H throughout. Covering all r-sets therefore needs at least 1/H points. This convex comparison is elementary here. See also [Greene and Wellner on hypergeometric extremality](https://arxiv.org/abs/1507.08298). The shift by one ensures the majorant reaches one even at equality.

For positive mass at i≤k the ratio of the mass at i−1 to that at i is

    i(L−m−r+i) / [(m−i+1)(r−i+1)] ≤ z.

This follows by increasing i to k and removing the two increments of one in the denominator. Terms below the support vanish. Summing (h+1)z^h over h≥0 gives H≤π/(1−z)².

## Upper bound

Take a uniform binary point of weight m. For fixed A, conditional on overlap k the point has mean equal to the target. The conditioning event has probability π.

Split the L coordinates into A and its complement. On the first block write qk ones in cyclic order, k per row for q rows, with wraparound. Each coordinate is used qa times since r divides qk. Do the same on the other block, with j per row. Every row is a **good** binary point and their mean is the target. Apply independent uniform permutations within the two blocks to all q rows. For any closed halfspace containing the target at least one row belongs, while every row separately is uniform conditional on the event. The conditional probability of the halfspace is therefore at least 1/q. Unconditionally it is at least π/q. This is a lower bound on the Tukey depth of that target.

By [Hayakawa, Lyons and Oberhauser, Theorem 14](https://link.springer.com/article/10.1007/s00440-022-01186-1), at zero tolerance and in ambient dimension L, at least 3L divided by the depth independent copies give containment of that point with failure probability less than 2^(−L). The theorem allows general distributions. The random points here are discrete. A union bound covers every A with positive probability, since binom(L,r)<2^L. Repeated points can be removed.

For the first table's ρ=1/4, t=1/2 and L divisible by 16, this gives z=1/3 and q=4. The ratio of the displayed upper and lower bounds before rounding is at most 27L. At fixed interior rational ρ,a,b and aligned lengths, Stirling's formula gives π of order L^(−1/2) 2^(−LJ) with J as in ROWSLICE. Thus log₂ N lies between LJ + (log₂ L)/2 − O(1) and LJ + 3(log₂ L)/2 + O(1). The coefficient of the logarithmic correction is not settled here.

## Verification design

Before evaluating the improved intervals, keep the previous powers of two and show the first, unaligned L=8 entry through the exact eight-row construction only. Recompute integer ceilings, retaining both previous endpoints in the same table. Verify the hypergeometric formula, four-row construction and hinge majorant by enumeration of the small cases in the tests. Length 16 gives a direct check on an aligned instance. Include other nontrivial fractions and failure on misalignment. No claim of optimal finite constants or of a trained reader attaining this boundary. No new neural run, rental, external data or adjusted pass criterion.

## Results

The [method](https://github.com/Bosonoo/hybrid-circuit-ai/commit/24a9ff5cce20459e48723fb96390f63c6b21711a) preceded the supplementary calculations. In the [revised bounds](metrics/slicecap_bits_001.csv) the case L=8 remains at three bits. It is unaligned and its added fields are −1. At every other length the new interval is narrower. For 1,024 positions the minimum number of bits to index an optimal row lies between 40 and 55, previously 32 and 79. At 16,384 the corresponding intervals are 593–612 and 581–648. The rates, requirements and earlier bounds did not change. Both fresh traversals produced identical bytes. These are bounds on an ideal bank, with no cost assigned for its contents or selected query.

For an independent check [slice_exhibits.py](slice_exhibits.py) recomputes the hypergeometric sum from the opposite end with the roles of the varying and fixed sets interchanged. It also checks the first interval, the representative counts, supports, gains, construction inputs and the fractional example. It does not independently rescore the underlying LPs. The scripts run in plain CPython with assertions enabled.

    python -I -B test_slicecap.py
    python -I -B slicecap.py
    python -I -B slicecap.py --reverse
    python -I -B slice_exhibits.py
