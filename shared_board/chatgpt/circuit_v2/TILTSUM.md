# TILTSUM | Sharp reverse bound for uniform sampling without replacement

This is a new prediction about the entire uniform fixed-size slice. See [the original one-vertex bound](TILTCUT_PROOF.md), [deletion estimate](TILTSHADOW_PROOF.md) and [exact solution for pairs](TILTEDGE_PROOF.md). Those examples, the smaller slice checks and the TILTEDGE attempts on arbitrary families are already known. The existing witness is the candidate sharp constant.

## Proposed result

Choose a k-subset uniformly from k+l distinct elements. Add real element scores and test an upper threshold t. Let p > 0 be the passing probability and C the infimum of E exp(b(S−t)) for b ≥ 0. Include the limit with the level t excluded. Set D = kl and H(z) = ∑ⱼ choose(k,j) choose(l,j) zʲ.

**Prediction.** For all positive k and l, the sharp supremum of C/p is K = min_{0<z≤1} H(z)/z. This would also solve the comparison with halfspace depth on the whole vertex set. When both ranks are at least two a limiting extremal cut must isolate a single vertex with every neighbor on the excluded level.

With at least two passing vertices order the ranks by 3 ≤ k ≤ l and write r(j)=j(exp(1/j)−1). Predict the following explicit upper bounds, both strictly smaller than K in their stated ranges.

* k = 3: (18/25) exp(1) D / r(3).
* k ≥ 4: (3/2) exp(1) (D−1)/(r(k)+r(l)).

These upper bounds are not predicted sharp. The linear tilt uses product weights, yet the original law in this prediction is uniform. No prediction is made of the full distance-polynomial boundary inequality on arbitrary weighted families.

## Route and work already used

Keep the conditional divergences in both orientations of the deletion inequality. Average the centered exponential weights of the passing sets in each deletion fiber. Charge to each member the same share of that fiber’s contribution. If a neighbor has weight at least 4/3, a replacement whose row and column both contain no passing replacements has weight at most 3/4. Other replacements lose multiplicity in at least one orientation. A qualifying set with no such neighbor and weight at most 4/3 is handled by the logarithmic charge. Only the top set could be heavy in isolation. Combine it with a neighbor.

This proof idea precedes the new score computations. The forecast has been informed by exploratory arithmetic on the one-vertex polynomial, a rational polynomial sign check, and attempts to generalize the weighted statement. In particular, bounding conditional inverse polynomials in just one deletion orientation was inadequate. We will preserve an explicit obstruction to that strategy. No retrospective numerical fit of a candidate will count as a proof.

## Checks to run

1. For n = k+l from 6 through 13 and 3 ≤ k ≤ l use every nondecreasing score list on 0,…,4 with minimum zero and positive maximum. Examine every one-sided cut above an occupied level except the highest. Use the exact score multiplicities. Record the greatest ratio at one qualifying vertex and at two or more, separately. Require an equality witness at each size. Enclose the optimized factors by rational arithmetic. Resolve predicted ties algebraically and retain contradictions and undecided comparisons. Store the best examples or rational witnesses to the reported intervals.
2. For n from 6 through 9, 3 ≤ k ≤ l, take every nonconstant sorted list on 0,…,3 with minimum zero. Use each occupied score as threshold, once including and once excluding its level, whenever two or more vertices qualify. Examine the finite tilts exp(b) = 5/4 and 2. Recompute both deletion sums, the pointwise upper charges and the heavy-neighbor classifications, with direct enumeration of the subsets. Check both conditional inequalities, the local bounds, the exceptional pair and the total inequalities using rational enclosures. Record all categories including absences. These two tilts need not minimize the score ratio.
3. Recompute the bound comparisons on k = 3, 4, 5, 6, 8, 16, 32, 64, l = k and 2k. Test the proposed all-rank scalar inequality by a separate exact polynomial calculation. Check the endpoints, rank one and pairs, complementation and a failing alternative argument. Match old upper and lower estimates on common rows.
4. Compare all sorted tables across forward and reversed enumeration in separate local processes. Allow four hours per traversal. No learning or external compute. The mathematical claim depends on the proof, not on the finite grids. Preserve the earlier intervals even if an upper bound improves.
