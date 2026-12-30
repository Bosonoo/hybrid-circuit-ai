# GAPCURVE | A sharp one-position ceiling and four irrational optima

This is a **retrospective** analysis. The [LOSSPACK](LOSSPACK.md) bounds, including the failed prediction, came first. We examined the five unclosed intervals, estimated the fixed-level optima at selected rational values, inferred candidate formulae and then tested the proposed inequalities over entire intervals. The following claims are mathematical statements about a specific common convex read, not predictions about language quality.

[Exact one- and two-position constructions](gapcurve_exact.py) · [Sampled LPs](gapcurve.py) · [Upper and lower bounds](gapcurve_cover.py) · [Generation](gapcurve_study.py) · [Arithmetic verifier](gapcurve_proof.py) · [Tests](test_gapcurve.py)

## Quantities and conventions

See [COATTAIN](COATTAIN.md) and [BUDGETREAD](BUDGETREAD.md). A categorical old row is a column of the matrix D. Its entries are target probability minus each rival probability. Old rows may be chosen from the convex hull of the individual old word columns C and zero. For each incoming word h is its rival minus target vector. H is the coordinate maximum. Assume at least one harmful comparison and require an initial margin at least μ>0. Require a uniform compulsory replacement rate in all rows. A read uses the same convex weights through the stop.

Let t be the reciprocal adaptive price and m the reciprocal static price. Then 0<μ≤m≤t≤1 and the adaptive advantage in critical fractions is

    g(t,m) = t/(1+t) − m/(1+m).

For every h a bank mixture d exists with d≥t h componentwise. Conversely those mixtures guarantee reciprocal adaptive price at least t. The corresponding static statement replaces the collection of h by H. The completion step uses a mixture giving margin μ to pad a cheaper positive cover. We optimize the difference on one bank. We do not subtract optima on two different banks.

## One categorical position

Let k count rivals available as both old and new words. Write S=max(1,min(n,k)) for n memory rows. At a given μ≤t≤1 the exact smallest m is

    max(μ, min over 1≤s≤S of m_s(t)),    m_s(t) = max(t/s, t−(1−t)/s).

Take an extreme static price multiplier. It has at most n positive coordinates. Restrict it to the incoming rivals and normalize those weights to sum to one. Call the result p. Every d covering any incoming rival is nonnegative at every other coordinate. Hence p·d≤m. Among the shared rivals order p in decreasing order and take the first as the incoming letter. If there are no shared rivals, any harmful letter forces every active comparison to be at least t.

For that first rival a covering point uses target mass x≥t. Its first comparison is at least t. Other active comparisons are x minus their own old mass and are nonnegative. The shortfalls below t can only occur on the remaining shared rivals. Each shortfall is at most t, their sum at most 1−t. Unshared rivals can have no shortfall. The nonincreasing shared weights are a mixture of uniform initial segments with leftover mass outside the shared set. Explicitly, the uniform segment of size s has coefficient s times the difference between weights s and s+1, using zero after the last. A segment of length s incurs average shortfall at most min((s−1)t,1−t)/s. This proves the lower bound.

For s≥2 choose s shared rivals. In row j use target mass t and spread min(t,(1−t)/(s−1)) onto each chosen rival apart from j. Leave spare mass empty. No active coordinate exceeds t. Each has a row giving t and the row average achieves m_s. Against uniform rival weights on those s, every row averages exactly m_s. Use only target mass t for s=1. If the margin floor exceeds m_s, interpolate each row toward target mass t alone to raise the margin to μ. Duplicate rows as needed. Thus the lower bound is attained.

For fixed s the best t is max(1/s,(1+sμ)/(1+s)). Up to the crossing, either the margin is fixed or m=t/s and g increases weakly. After the crossing m=t−(1−t)/s, with slope greater than one. With no active floor the largest difference is s(s−1)/((s+1)(s²+1)). Subtract it from 3/20. The numerator over 20(s+1)(s²+1) is (s−3)(3s²−8s−1), nonnegative for every positive integer s. Thus **15 percentage points is the sharp one-position ceiling**, attained for three shared rivals, at least three rows and μ≤1/9. With two binary positions AA and incoming AB, BA, store each of those alternatives with mass 1−μ and the target with mass μ in its row. This achieves the global elementary bound 1/2−μ/(1+μ) with two rows.

## A two-position frontier with an irrational maximum

Both positions have letters A, B, C. Target AA. Old words AA, BA, CB. Incoming BB and CB. With nonnegative old masses x,u,v of sum at most one the old advantages are

    (x−u, x−v, x+u−v, x+u).

The incoming harms are (1,0,1,0) and (0,1,1,0). Cover the first. Then x−u≥t and x+u−v≥t, giving x≥t+v/2 and v≤(1−t)/2. The second comparison is at least max(0,(5t−1)/4). Cover the second. Its first comparison is at least max(0,2t−1). Both third comparisons are at least t and the fourth is nonnegative. Mixing the covering points to balance their first two lower bounds gives m≥max(μ,f(t)) with

    f(t) = t/2                    for 0<t≤1/5
           4t²/(1+3t)             for 1/5≤t≤1/2
           (6t−1)/5               for 1/2≤t≤1.

Equality needs only two rows. For t≤1/5 take (x,u,v)=(2t,t,2t) on the first. Above 1/5 take (t+(1−t)/4,(1−t)/4,(1−t)/2). For the second take (t,min(t,1−t),0). The lower bounds at the first two coordinates are exact, and no column exceeds t on either of these two. Raise the old margin as in the one-position construction when necessary.

In the middle interval g(t,f(t))=t(1−t)/((1+t)(1+3t+4t²)). Its derivative has sign 1−2t−11t²−8t³+4t⁴. This polynomial decreases there and changes sign between 1/5 and 1/4. The other pieces increase on the left and decrease on the right. With a margin floor use the greater of this root and the t giving f(t)=μ. At μ=1/4 this gives **t=(3+√73)/32**. Hence even the maximum difference at a rational floor on a finite ternary input can be irrational. This does not contradict rational answers at every rational fixed level.

## The five supplementary proofs

Inputs use account 0 through 47, roles 0 through 2 and index 3×account+role. Put μ=1/4. In the following table the maximum is t*/(1+t*)−1/5 except for the zero case. Values rounded to nine digits here are absolute fractions. The table of [bounds](metrics/gapcurve_extrema_001.csv) brackets each nonzero value strictly to 10⁻¹² using integers.

| Index | P(t) | Q(t) | Proof begins | Optimizing t* | Maximum |
|---|---|---|---|---|---:|
| 5 | 3t²−t | 1+t | 1/2 | (5+√73)/24 | .160750117 |
| 34 | 4t² | 1+3t | 1/3 | (3+√73)/32 | .065111215 |
| 35 | t | 1 | 1/4 | any feasible t | 0 |
| 107 | 2t² | 1+t | 1/3 | (1+√33)/16 | .096535165 |
| 141 | 3t² | 1+2t | 1/3 | (1+√13)/12 | .077350098 |

Prove m≥P(t)/Q(t) from the indicated starting point through 1. For t≤t* the margin floor gives the upper bound directly. Above t* the difference with m=P(t)/Q(t) decreases. On index 5 it equals 2t(1−t)/((1+t)(1+3t²)). In the three cases P(t)=at² it equals t(1−t)/((1+t)(1+(a−1)t+at²)). For 1/3≤t≤1/2 the numerator has logarithmic derivative at most 3/2. The denominator has logarithmic derivative at least 2/3+7/6, using a≥2. Above 1/2 the numerator decreases and the denominator increases. At index 35 the diagonal forces equality. At the nontrivial optimum 4P(t*)=Q(t*).

### Checking the upper bound on the difference

For each h take the joint polytope of nonnegative old coefficients y of mass ≤1 and t≥1/4 with Cy≥th. Every h in these inputs has a coordinate equal to one, so t≤1. For a direction minimizing projected score in a slice it suffices to consider vertices of the slice. Between consecutive joint vertex levels, each such vertex lies on an edge, with coordinates affine in t. If its minimal face had dimension at least two, intersecting with the slice would leave a segment through it. A slice at a knot is covered by continuity, since one can approach any point from either adjacent nonempty interval by convex interpolation.

At any t select a static price multiplier and, for each h, a point minimizing that projection in the slice. Its projected score is no greater than that of the actual bank mixture covering h. Each is therefore at most one against this multiplier. The extra vector μ times all ones has the same bound. To certify the static price is at most Q/P it suffices to combine these vectors with nonnegative weights summing to Q and obtain a vector dominating P H. Multiplication by the static multiplier proves the claim. Replacing any projected point by a componentwise lower vector only makes the certificate more demanding.

The [intervals](metrics/gapcurve_spans_001.csv) specify the common refinement of the knots. Retain lines undominated at both endpoints and order them lexicographically by the concatenated endpoint vectors. For each h use the coordinatewise minima at each endpoint, interpolated. Where these are too weak, the [tree](metrics/gapcurve_paths_001.csv) branches on a particular h and appends the selected segment itself. Every alternative must be checked, in order. Branch paths give segment indices from root to node, all zero-based. At a leaf the vector order is μ times ones, one lower vector per harm, then the appended segments in branch order.

Each leaf contains pairs of nonnegative integer weights for the left and right endpoints. Each endpoint has the same positive total. Normalize separately and multiply by Q at that endpoint. Interpolate the resulting weights. The weighted sum of linearly varying vectors minus P H has degree at most two. Test its three Bernstein coefficients, namely the two endpoint values and the average of cross-products minus the mixed coefficient of P H. Nonnegativity proves the inequality throughout the interval because the three basis functions are nonnegative. The code uses an LP to find certificates and direct rational arithmetic to check them.

### Matching lower bound

For each nontrivial pair, the [lower table](metrics/gapcurve_lower_001.csv) supplies one legal edge per h on the first interval, which brackets t*. Use the two active comparisons j,k given in the extrema table, in the compressed profile order of [ROWBUDGET](ROWBUDGET.md). Assign unnormalized weights (2t,1−t) on index 5, (1−t,at) for the three laws P(t)=at². Their sum is Q. The three polynomial coefficients certify that each chosen projected advantage is at most P. At t* the normalized projection is therefore ≤1/4. Store the corresponding columns and a margin column equal to one quarter of the target. Each harm is covered at its own column. The margin column protects the initial read, and the normalized projection divided by μ proves static price four. This attains the proposed difference, completing the proof.

## Replay and checks

```text
python -I -B gapcurve.py
python -I -B gapcurve_study.py
python -I -B gapcurve_study.py --reverse
python -I -B gapcurve_proof.py
python -I -B gapcurve_exact.py
python -I -B test_gapcurve.py
```

The first command reproduces a discovery grid of ten rationals per case. The next two generate and compare certificates in forward and reverse orders. The fourth checks all 14 intervals, 93 tree nodes, 85 leaves and 42 lower choices with an independent representation of the polytope. Dividing by t gives old variables and an unused slack summing to 1/t≤4 with Cy≥h in the scaled variables. Clip that simplex, then map back. This program imports no optimization or training code. It shares input parsing with rowbudget_proof.py. A certificate is valid only if it covers every required child.

At one position we checked all 7,770 unordered banks with three rows, a four-letter alphabet and mass in thirds including unused mass. There are 35 distinct row choices. On 3,674 readable banks and seven nonempty rival dictionaries, none of 25,718 decisions violated the bound. Two attained 3/20. Additional construction tests cover up to ten rivals. The two-letter-position formula matched a separate fixed-level vertex computation on 120 cases. Nine tests passed after fixing a doubled filename prefix in a damaged-proof test. The standard library is sufficient. The two main proof generations took 15.706 and 16.190 seconds on this run.

Across the original 144 inputs, the earlier packing method matched 139 values at μ=1/4 and all 144 at μ=1/2. Adding the five retrospective proofs gives exact maxima for all 288 settings. Only **five** at μ=1/4 strictly exceed the previous two fixed-level separations, still below the predicted twelve. These values are mathematical limits over permissible memories. There is no claim that any of the six trained readers chooses the constructions.
