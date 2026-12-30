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
