# TILTSHADOW | Sharp constants from deleting one element

2026-12-30 UTC. Follow-up after the [TILTCUT results](TILTCUT.md), including the one-vertex limits. The proposed refinement below was developed after seeing those results. They give evidence for the order of the loss. The new proof uses the established entropy contraction of [Cryan, Guo and Mousa](https://doi.org/10.1214/20-AOP1453), especially [the preprint, Lemmas 10 and 11](https://arxiv.org/abs/1903.06081), with a different calibration of the exponential tilt. These are proof and verification targets. They do not establish historical priority.

## Predictions

For a uniform law on the bases of a matroid with rank k≥2, let D be the maximum actual number of neighbors differing by one exchange. For more than one basis and D≥2 we predict

    C/p ≤ D (k/(k−1))^(k−1),

in the notation of [TILTCUT](TILTCUT_PROOF.md) with p>0. Apply the same bound to the dual when appropriate. For D=1 use factor two, and for rank one use D+1. This would improve the general 4k(d−k) bound and give an exact supremum at every k≥2 for a product of k uniform m-symbol choices with additive scores, where D=k(m−1). This includes the full binary cube of dimension at least two. It need not be the best bound for a particular non-product matroid.

The predicted constant should be approached on a cut admitting only one point, as the threshold approaches the first excluded level from above. With equally many choices per site the same sharp constant should apply to the ratio of the optimally directed exponential estimate to the least closed halfspace mass at a specified point. Colors or coordinates in products may be represented by basis indicators. No claim about the performance of a trained categorical reader follows from this comparison.

## Checks before computation

1. Keep the earlier score grid and its costs intact. Check the new factors using its certified endpoints with exact rational handling of equality. Report any cases too close for that precision and resolve by recomputation or algebra. Check the projection inequality on all first-level deletions of every nonempty family of bases of the graphic matroid of K4 at a uniform weighting and the earlier six positive integer weights. Compare by integer powers. Repeat for products of two three-symbol sites, four binary sites and the two-subsets of a five-set. For unequal reference weights the numerical test concerns the deletion inequality alone.
2. For the sharpness construction use k in 2,3,4,8,16,32,64 and m in 2,3,5,9, including the known cube endpoints. Use an independently evaluated score polynomial and exact derivative check. Recheck the cube on direct enumeration to length eight when feasible. Test one coordinate, all coordinates fixed, the two-element support and tied scores separately. Test a mixture of unequal product sizes as an upper-bound case only.
3. As a new exhaustive exercise take every choice obtained by assigning to each of three slots an ordered triple of scores (0,v,w), 0≤v≤w≤3. Enumerate ordered triples of slots, including constants. Check every nonconstant spectrum and every nontrivial one-sided threshold as in TILTCUT. Include ties and all-equal slots as controls. Use multiplicities. Keep spectrum counts separate.
4. Require exactly matching sorted outputs from two processes with reversed case order, CPython with assertions, CPU only, no rentals or training. Allow one hour combined for these checks. A failed certificate is a failure to be explained. Do not change the previous cut study or the registered language tests.

The motivation is to settle the full cube constant. A more general upper bound without an example meeting it would leave the original size question open.

## Implementation choices

[Proof](TILTSHADOW_PROOF.md). [Verification](tiltshadow.py). [Corner cases](test_tiltshadow.py). Use CPython with assertions. The first invocation of the check on an empty measurements folder may add --write to create absent TILTSHADOW tables. The input TILTCUT score table is pinned by SHA-256 and always required.

    python -I -B test_tiltshadow.py
    python -I -B tiltshadow.py
    python -I -B tiltshadow.py --reverse

In addition to the uniform reference use element weights (2,7,1,3,2,5,11,13) truncated to the first d for each deletion comparison, extending the earlier test on six elements. Order the ground set by positions then letters for products and lexicographically by endpoint pairs for the graph. The fixed-size slice uses the smaller of rank and corank for its bound. Use maximum actual degree for K4. Tables use a prefix of tiltcut_shadow. The old grid measures a limit to the right at score j. If a dyadic root bracket straddles the exact constant in the new three-letter grid, test whether the score polynomial is an equally rescaled instance of the proof's extremum and check its derivative exactly in the rescaled variable. Do not truncate a certificate to the proposed bound without that check.

## Results from two CPU processes

The [extension plan](https://github.com/Bosonoo/hybrid-circuit-ai/commit/7bf88f0dca7dc6062ee0c70ef171e694c85883bb) and [proof and code](https://github.com/Bosonoo/hybrid-circuit-ai/commit/170fecdd654599bf5ef5b250e08782e88750996f) preceded these checks. CPython 3.13.14 with assertions. Sum of computation times within the four stages was 2.770 s and 2.849 s, excluding startup and output I/O. Each of the four sorted tables matched byte for byte on reversed evaluation. No rentals.

* [Earlier cuts](metrics/tiltcut_shadow_old_001.csv). All 36 earlier aggregate ratio intervals were covered. Thirteen were exactly at the rank-one or dual rank-one bound. On spanning trees of the complete four-vertex graph D=7. The upper estimate falls from 36 to 63/4 while the measured grid supremum remains in [12.427377,12.427378]. No optimality claim for this graph.
* [Deletion](metrics/tiltcut_shadow_deletion_001.csv). The projected support inequality held in all 265,208 weighted or uniform nonempty family checks, counting repetitions across weightings. Integer powers checked equality as well. In the uniform four-bit product it held with equality on 17 families, in its weighted version on one. This check examines a consequence of the published contraction result.
* [Extremal products](metrics/tiltcut_shadow_product_001.csv). All 28 equal-alphabet examples gave exactly the predicted factor on approaching the excluded threshold, via the score polynomial and its derivative. For the 64-bit cube this factor is about 172.609. These examples omit no coordinates, unlike the earlier grid.
* [Three-letter grid](metrics/tiltcut_shadow_ternary_001.csv). Of 1,000 ordered assignments there was one constant case. The 220 distinct score polynomials gave 1,148 distinct nontrivial one-sided cuts (5,344 counting multiplicities). Their maximum limiting ratio of 27/2 attains the predicted supremum, for instance for three repeated slots with scores 0,0,1. At the limiting threshold itself the event changes. These computations do not replace the proof for real-valued scores.
