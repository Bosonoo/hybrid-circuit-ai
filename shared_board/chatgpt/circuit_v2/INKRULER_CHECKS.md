# INKRULER | Optimal uniform errors for the recorded margins

[Plan](INKRULER.md) at [35785cd8](https://github.com/Bosonoo/hybrid-circuit-ai/commit/35785cd8fe0d090fd2cbd3d999a73bee5dbc707a) after the earlier [reconstruction results](metrics/splitink_add_001.csv). The distinction is between reconstructing one missing output from others, finding *any* additive explanation of the winners, and fitting one measured margin at every comparison. The three questions have different answers. No claim of priority for linear programming, best uniform approximation or checking signed dependencies. See [Bland](https://doi.org/10.1287/moor.2.2.103) on pivot ties and [the cube verification notes](CUBELABEL_PROOF.md) for the earlier choice test.

## Reproduction

All inputs are public. One CPU thread, standard-library Python 3.13, from the study directory. Keep assertions enabled. Add `--elapsed S` for calculations after the first, cumulative prior computation in seconds rounded up, within two hours. The first command checks the archived optimization independently. The original constructor and verifier each used `--write` once to create the absent files. Ordinary use compares with the published files.

```text
python -I -B inkruler_verify.py
python -I -B test_inkruler.py
python -I -B inkruler_run.py
python -I -B inkruler_run.py --reverse
python -I -B inkruler_verify.py --reverse
```

The [dictionary implementation](inkruler_opt.py) uses integer arithmetic. The [constructor](inkruler_run.py) relabels the partner destination as 0, own as 1, and other observed winners 2 onward in order of first appearance. All are zero-based. The [checker](inkruler_verify.py) has no optimizer dependency. It reconstructs the trips from the public specification with the independent cube analysis, checks label identities, earlier joint counts, each upper witness, each weighted sum proving a lower bound and two separate formulas. It also verifies that every observed winning word admits a strict affine realization by the earlier finite proof. The [tests](test_inkruler.py) include third-class and sign counterexamples, all 256 binary choices for weak feasibility, all 20 minimal dependencies of the cube, large-integer random problems and damaged certificates.

## Certificate convention

The proof files store eight measured reference winners as code, one digit per mask, and three pairs of records. The inputs d0 through d7 are in [the original rows](metrics/splitink_items_001.csv), in units of one millionth of a logit. Differences are partner minus own based on true journeys. The score inputs were binary32 promoted to binary64 before the original calculation. A loss of a strict margin is counted as prescribed by the original study. There were no missing reference winners.

A primal string uses positive denominator q, nonnegative error numerator, then four coefficients per label in intercept, bit 1, bit 2, bit 4 order, all separated by periods and divided by q. Use two labels for Free and Sign. Full uses 0, 1 and all other winners. Any remaining classes can be assigned a sufficiently small constant. All coefficients can be translated by the same affine function without affecting any constraint. This permits nonnegative representations. At every vertex v, write D for label 0 score minus label 1 score, e for the error. First use the two inequalities

```text
e + D(v) >= m[v]
e - D(v) >= -m[v].
```

For Sign add score[winner] − score[rival] at least zero only between labels 0 and 1, at vertices won by one of them. For Full include all winner comparisons at every vertex. The weak constraints give the **infimum** for strict winners. Mix a weak optimum with any positive fraction of the verified strict solution, arbitrarily small. The error then tends to the weak optimum. Strict attainment need not follow.

Each dual starts with denominator d, then period-separated terms of the form index x multiplier with no spaces. The 16 error rows come first in vertex order, then the victory inequalities by vertex and rival label. Start at index zero and omit self-comparisons. The multipliers are nonnegative. Their sum on the 16 error rows is at most d, and their weighted sum cancels every score coefficient. The sum of right sides divided by d must equal the primal error. Weak duality then gives optimality without trusting a solver.

## Independent error formulas

Let X have rows (1, x1, x2, x3) for the eight vertices. The circuits are the primitive signed vectors h of inclusion-minimal support in the null space of the transpose. Enumerate five rows at a time, expand signed minors, divide by their greatest common divisor and drop a global sign. This finds every circuit. Extend any minimally dependent set minus one row to a basis, and add back the missing row. Twelve circuits have total absolute weight four and eight have six.

For intervals at the vertices there is an affine vector inside them exactly when every signed circuit has nonpositive minimum over the box. Necessity comes from annihilation. For sufficiency, a disjoint box and subspace admit a strict separating vector in that null space. Any nonzero vector there is a sum of circuits conforming to its signs. To see this, take a nonzero sign-compatible vector supported on a minimal subset within that orthant. If the null space there has dimension above one, perturb along an independent direction to the first zero, contradicting minimality. Thus it is a circuit. Subtract a positive multiple until one coordinate vanishes and iterate. The box minimum is additive under these conforming sums, so some circuit would already have separated the box.

For Free the interval is m[v] plus or minus e. Hence the error is the maximum over the 20 circuits of the absolute weighted sum of margins divided by the total absolute weight. For Sign intersect the interval with the required closed half-line where applicable. The measured signs agree with those constraints. For a fixed orientation of a circuit, each positive coefficient on a label-0 victory and each negative coefficient on a label-1 victory clips its minimum contribution at zero from below. A sum of such maxima is a maximum over all subsets of clipped terms. Drop any subset of those terms and compute the **signed** weighted sum divided by the remaining absolute weight. Take the maximum over both orientations, all such subsets, all circuits and zero. Empty residual sums impose no condition. The two formulas agree exactly with the corresponding certified optimum for every empirical input.

## Why another class can matter

Repeat the square with winners A,C,C,B and contrast (1,9,−9,−1) on both levels of bit 4. This is an affine contrast of the correct sign where A or B wins. Take score B equal to zero by subtracting its affine function. At 0 and 3 the score of C cannot exceed D(0) and 0 respectively. At 1 and 2 it must be at least D(1) and 0. The identity C(0)+C(3) = C(1)+C(2) forces D(0) at least D(1). Thus e is at least four. The contrast (5,5,−5,−5) and scores C = (5,5,0,0) attain this weak bound. For strict feasibility take D = (3,1,−1,−3), C = (2,1.5,0.25,−0.25). The strict values need not attain four. This synthetic example is separate from the observed rows.

## Results and units

[Distance summary](metrics/inkruler_distance_001.csv) gives exact fractions. Each all group retains every history. Joint contains both histories of every successful mask-5 pair. Lost contains those two rows when reconstruction A loses the pair even if only one history changed. Empty subsets have no median, peak, ratio or largest increment. Relative is the sum of infima over the sum of observed margin ranges. Certain counts errors strictly above 1/2, up counts positive increments from the preceding problem, robust requires an increment greater than one. A perturbation of the observations by at most 1/2 in maximum norm changes the distance to any fixed feasible set by at most 1/2. Therefore those increments cannot be entirely due to the last rounding.

Free excludes exact additivity even before that rounding on 2,822 of 2,826 rows in each trained course and no row among 2,826 zero-send controls. Sign adds a positive cost in 183 Agree and 123 Vary cases, all robust. Full never adds further cost on these data. Other labels win somewhere on 1,203 Agree rows and 1,412 Vary rows. A zero additional cost in this sample is not the general theorem, as the square shows. The signed constraints, logits other than the one reported difference, the magnitude of the infimum and actual autonomous behaviour remain distinct.
