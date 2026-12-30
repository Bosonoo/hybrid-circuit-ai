# SMOOTHWIRE | How much score separation can survive repeated exchanges?

30 December 2026 UTC. Theory extension of [PAIRWIRE](PAIRWIRE.md) motivated by the [width failures](MASSWIRE.md). This note separates a **noiseless score margin** from a **channel noise radius**. A smooth transition with no access to the population can represent the correct winner at every finite population and have a vanishing worst-case score gap. We give the sharp population exponent here. This is a mathematical development following the earlier experiments. None of the following protocols is supplied to a learner.

## Model and result

There are n identical sites. One initial bit equals one and every other bit is zero. Each of T events marks two sites for an exchange of their bits. T is fixed while n grows. Any sequence of pairs is allowed, including repetitions. Each site sees only its own bit, its own marks, the public schedule and normalized aggregate signals. A site does not learn its partner's address. No individual identity or explicit n is supplied. At each of a fixed finite number of steps, identical rules update each site's state and may form shared averages of local sends. State widths and weights are fixed with respect to n. Public states, feedback and positive-weighted means with nonvanishing limiting denominator after normalization are allowed. Assume that local computations extend smoothly to a neighborhood of the all-background trajectory, including for any possible local history inserted at zero population mass. The same is required of the final local scores. There is no division by a quantity tending to zero or change of program based on a received real number via a discontinuous branch.

* Terminal ranking. The margin is the true holder's score minus the greatest other score. Over all histories its largest possible asymptotic order for a fixed smooth system is **n^(−floor(T/2))**.
* Local signs. Require positive score at the holder, negative elsewhere. Take the smallest correctly signed score. The sharp order is **n^(−ceil(T/2))**.

The upper constants can depend on T and the particular system. No supremum over weights chosen separately for each n is asserted. One bounded polynomial update, with a clock bit and one scalar mean per event after a common opening mean, attains the exponents simultaneously for all fixed T. It can output both scores at every prefix. An unequal comparison can be very small. In particular this result does not promise useful accuracy on hardware or robustness to perturbing the broadcasts.

## Why a polynomial appears

For a fixed horizon, collect each site's complete local record as a word. The word of all zeros is the background. Write z_v for the integer count of each other word v, x=1/n and q=xz. At most 1+2T sites differ from background. For each possible local word v, even a hypothetical one with count zero, simulate its update on the shared signal. Each next mean is

    m = u_0 + sum_v q_v (u_v − u_0).

Here u_v is the current send of a site of word v and u_0 that of a background site. The calculation is causal because identical prefixes have identical current states. Thus the final score of a particular site is a smooth function F_v(q). Normalizing a weighted sum uses this formula twice, then division by a nonzero smooth function. A fixed finite cascade of such operations is covered. The width-dependent quantity x is recoverable as the initial mean, but the limiting computation at x=0 must be regular.

## Alternating histories

Use two lanes, numbered 0 and 1, and r layers of two swaps each. Put one site in each lane at each layer 0 through r. Only one bit starts at one, in lane b_1 at layer 0. At layer 1 swap the two sites in lane 0 across layers 0 and 1, then do the same in lane 1. For layer l≥2 the swap at position j in {0,1} takes the site at layer l−1 in lane j XOR b_l and the site at layer l in lane j. The two swaps at a layer are disjoint. Inductively the occupied lane at layer l is the parity of b_1,...,b_l.

The two terminal sites have fixed words across all 2^r choices. Each intermediate site's word depends on just one bit, the choice of outgoing connection, since its incoming exchange has fixed position. Each opening site depends only on b_1. Thus the **histogram is affine** in those bits. For an odd total 2r+1 add a last disjoint swap of two fresh sites. For a local sign test at length 2r−1 omit the second swap of layer r. Lane 0 of the last layer still receives the token exactly for even parity. The same reasoning covers r=1.

In the first two cases take the score difference of the two terminal sites. In the last case take the score of lane 0 alone. At even length the same difference also bounds the local sign margin up to a factor of two. Multiply by (−1)^(sum b) and average uniformly over all choices. Every polynomial of degree less than r in q vanishes in this average, because after substitution each monomial misses at least one bit. Taylor expansion through r−1 therefore leaves only O(x^r). The minimum signed value is bounded by this average. This proves the upper bounds for r≥1. With r=0 boundedness near zero suffices. If the ranking is correct throughout this family, every one of these signed comparisons is nonnegative, so each is individually O(x^r) for fixed r. In particular a successful smooth system must cancel all lower Taylor orders on these rays.

## A bounded recurrence reaching both orders

Use x from an opening average. Initialize a_i to +1 for the holder and −1 elsewhere and p to 1. At the start of block r+1, after 2r exchanges, maintain the correct signs and

    p x^r ≤ |a_i| ≤ x^r,      0 < p ≤ 1.

Store the first mark of the block as A_i, keeping the old scores. Form the mean E of A_i a_i. Immediately after that first exchange a local sign score at i is x a_i when unmarked, E−x a_i when marked. This is x times the appropriate previous score. For ranking alone a better margin is obtained by giving unmarked sites score a_i and marked sites −(p/2) a_i. If the holder was unmarked it scores at least p x^r and the marked sites score at most (p/2)x^r. Otherwise the partner is the unique positive scorer with value at least (p²/2)x^r.

Let B_i be the second mark. Form the mean Z of the following send based only on the old score and the two marks.

    a_i   on B outside A
    (p/4) a_i   on A outside B
    0   otherwise

For i outside B use the sign score just computed after the first exchange as the next a_i. For i in B use

    a'_i = (Z − (1−A_i) x a_i + (p/4) A_i x a_i) / 2.

Let j be the other site in B. If j lies outside A, twice this expression is x times a_j plus x(p/4) times the sum of both scores in A. The latter has magnitude at most (p/2)x^(r+1). Hence a'_i has the sign of a_j and magnitude between (p/4)x^(r+1) and x^(r+1). If j belongs to A the leading part vanishes, and twice the expression is x(p/4) times the old score at j's partner in A. This covers identical pairs as well. The magnitude is at least (p²/8)x^(r+1). Updating p to p²/8 proves the invariant. At even times use a_i for both outputs. Signed sends can be affinely encoded in [0,1].

All transitions can be polynomial in local state, broadcasts and marks, including a public parity clock. In fact p after r completed blocks is 8^(1−2^r). This very small constant is the cost of this particular construction. Optimal constants as T grows are a different question. The result concerns the exponent of n at fixed T.

## General form of the exponent

Let the possible nonbackground histograms form any fixed finite set. Assume an anchor, a linear functional a with a(z)=1 at every possible histogram. Counting the opening token is such an anchor. Specify a nonempty finite set of required strict score differences over the histograms, including comparisons with a fixed zero for signed tests. Score indices include local word and output coordinate. Require the comparisons at each histogram to be feasible. Define d as the least maximum total degree of real polynomials P_v(z), one per score index, satisfying the strict comparisons simultaneously. This d exists by interpolation.

For any fixed smooth anonymous protocol as above the minimum required score difference is at most O(n^(−d)). For d=0 use continuity. Otherwise replace every score F_v(xz) by its Taylor polynomial at zero through degree d−1. For each fixed x these are polynomials in z of degree below d. At least one comparison is nonpositive. The remainder is uniformly O(x^d) on this finite set. The same proof works with d−1 derivatives and a locally Lipschitz last derivative.

Conversely take such a polynomial score system and write P_v as the sum of its homogeneous components P_vj. Broadcast each nonbackground frequency in a separate mean and compute

    Q_v(q) = sum_{j=0}^d a(q)^(d−j) P_vj(q).

Then Q_v(xz)=x^d P_v(z). The finite positive minimum on the decision set gives the matching lower bound. This realization uses finitely many additional means, independent of n, and a read after the record is seen. The two-swap construction above does not require that many means. For the exchange task the alternating histories also prove the polynomial degree bounds directly. For the upper polynomial bound replace each mean by its sum and take x=1 in the recurrence. Each block then adds one to total degree in the histogram, and individual inequalities are preserved by the homogeneity on the original trajectories.

If the computations have only k derivatives, the last locally Hölder with exponent α in (0,1], put s=k+α≥1. For k=0 use Lipschitz functions. The sharp exponent becomes min(s,d), allowing arbitrary functions of that regularity. Finite compositions preserve the regularity locally in this range. For s<d take Q_v as above multiplied away from zero by the Euclidean norm of q to the power s−d and set the value to zero at zero. This is smooth off the origin, positively homogeneous of degree s. Derivatives up to order k scale with exponents at least α and extend by zero, as seen by successive difference quotients. For points a distance h apart with smaller radius at most 2h the two order-k derivatives are individually O(h^α). Otherwise integrate the derivative along the segment, whose radius stays at least h. The order-(k+1) bound there is O(h^(α−1)). This proves the Hölder condition. The truncated Taylor proof through order k gives the converse.

### A continuous piecewise linear computation

The width exponent for a Lipschitz circuit need not worsen past one. For each allowed histogram z choose the function

    H_z(q) = max(0, a(q) − 2 ||q−a(q)z||_1).

At q=xw for any allowed w it equals x for z=w and zero otherwise because distinct integer histograms have distance at least one. Linear combinations using any chosen consistent local scores give order 1/n using only rectified linear units. The dictionary construction can grow rapidly with the horizon. A more economical construction for exchanges is given below.

Put y_it equal to the bit at site i after t exchanges, u_it in {0,1} for its mark and b_i for its opening bit. Let c_t be the sum of the two pre-exchange bits at t and e_it=1−2u_it. Then

    y_it = e_it y_i,t−1 + u_it c_t.

Unrolling up to t−1 and multiplying by u_it gives, after averaging,

    x c_t = mean_i u_it b_i prod_{l<t} e_il
            + sum_{j<t} (mean_i u_it u_ij prod_{j<l<t} e_il) c_j.

Each coefficient is a mean of local sends in [−1,1] using past and present data only. The coefficient multiplying c_j lies in [−2x,2x]. Since c_j is zero or one, clipping the coefficient to [−2x c_j,2x c_j] implements this product from the available x c_j. Thus the common variables x c_t and the local x y_it are obtained by continuous piecewise linear operations. Products selected by local bits on bounded inputs are also implementable by clipping or rectification. Use score 2x y_it−x. This uses one initial mean and T(T+1)/2 further scalar means and needs no knowledge of n as a separate input. For T≥2 it gives the optimal Lipschitz exponent for terminal ranking, and for T≥1 the optimal Lipschitz exponent for local signs.

## Roles of precision and noise

The order above concerns the real score. If an adversary can change each delivered score by ε independently, strict ranking requires a gap greater than 2ε. Noise in the means is a different problem. The direct smooth histogram realization preserves its order for all perturbations of the transmitted frequencies smaller than c_T/n with some positive constant c_T. Indeed Q_v(x(z+δ))=x^d Q_v(z+δ), and by finiteness and continuity there is a common neighborhood with all required signs. This assumes each raw frequency is transmitted without depending on previous received frequencies. It does not grant such tolerance to the one-mean recursion. See [the separate channel calculation](PAIRWIRE_PROOF.md) for the sharp obstruction under its own contract.

For motivation and contrasting models see [Hahn, 2020](https://aclanthology.org/2020.tacl-1.11/) on a bounded influence estimate for soft attention and [Zaheer et al., 2017](https://papers.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html) on set functions. The alternating calculation is the usual polynomial threshold obstruction for parity applied to local histories. This note does not claim a new parity lower bound, universal failure of learned systems at any particular n or novelty for the general idea of interference caused by averaging.

## Development record

The first attempt at an argument followed a single path backwards one exchange at a time. To check whether this was wasteful, we ran an exploratory integer perceptron feasibility search over complete histories modulo site labels at horizons through five. It found polynomial score systems using lower degrees than the one-step expansion. Failure to find coefficients is inconclusive. The alternating histories and the constructive two-event recurrence provide the proofs independently. Numerical checks subsequent to these observations will be recorded separately.

## Exact finite checks

The proof is uniform in the finite environment size. The following checks are finite.

| Trades | Histograms | Active words with multiplicity | n in count | Labelled histories | Smallest sign coefficient | Smallest rank gap coefficient |
|---|---:|---:|---:|---:|---:|---:|
|1|2|5|4|24|1|1/2|
|2|9|31|6|1,350|1/8|2/8|
|3|66|283|8|175,616|1/8|2/128|
|4|712|3,601|10|41,006,250|1/512|2/512|
|5|10,457|60,456|12|15,027,990,912|1/512|2/524,288|
|6|198,091|1,282,323|14|7,950,169,528,574|1/2,097,152|2/2,097,152|

These are coefficients after dividing out x^ceil(T/2) and x^floor(T/2), respectively. They concern the specified construction. Histograms omit the all-zero word, including only active sites. Scores are checked with one spare inactive site and without it. The reported minima include that spare site. The largest number of distinct active sites is 1+2T. Labelled counts recover n times binomial(n,2)^T by the orbit multiplicities for each size from 2 to 2T+3. No loop over trillions of label assignments is required. A second holder computation agrees for T through five. A direct fraction implementation with sends in [0,1] agrees in 2,619 tests including every histogram through T=4 and selected lane families through T=10, with zero, one and seven additional empty sites. The piecewise linear construction passes those same tests. Short, even and long lane checks through r=12 cover 24,570 histories. The verifier also counts completions of every proper monomial support.

The exploratory search is reproduced separately. Each candidate uses one polynomial per active word, in the binomial basis of histogram counts. Perceptron updates occur on each nonpositive row in canonical order with an 80-pass cap. All histories have a margin of at least one in the resulting integer score units at degrees 0,1,1,2,2 for T=1,...,5. The two attempts at degrees 0 and 1 for T=2 and 4 left 5 and 9 unsatisfied comparisons. Negative search outcomes by themselves prove nothing. A constant sufficiently low score works for the background on this finite domain. This search can inspect the entire input and serves only to find polynomials. The online construction needs no such lookup.

Eight additional tests cover independent direct enumeration on four sites, label permutations, identical pairs through twelve exchanges, rational scaling, alternating signs, monomial cancellation, the binomial basis and recomputation of certificates. Both directions of the table checks passed. The two exact construction enumerations took 33.78 and 33.69 seconds on the local CPU. No fitting, private inputs or rental.

```
python -I -B test_smoothwire.py
python -I -B smoothwire.py
python -I -B smoothwire.py --reverse
python -I -B smoothwire_search.py
python -I -B smoothwire_search.py --reverse
```

Run from this directory with assertions enabled. Standard library only. Files in metrics start with pairwire_smooth_. Reading an archive never needs --write. The search reverses job order only, leaving the order of perceptron updates fixed. No measurements on fitted circuits are included here. [PINWIRE](PINWIRE.md) is a separate registered study.

See [REEDWIRE](REEDWIRE.md) for the single-scalar rectified construction and the interpolation argument for a fixed smooth activation.

See [RAYWIRE](RAYWIRE.md) for the normalized degree when no linear reference for the counts is available. Even two types admit an unbounded gap between raw and normalized degrees.

### Exact coefficients of the constructed protocol

Write r=floor(T/2) and p=8^(1−2^r). Its scaled minimum local sign margin is p. For T=2r the scaled minimum lead over the strongest competitor is 2p. For T=2r+1 with r positive, it is p². For a single trade the minimum lead is 1/2 if n≥3 and 1 if n=2. These are sharp for this realization. We make no claim that they are the largest coefficients among all protocols of a specified size.

Indeed, at the end of r blocks, every score has magnitude between p x^r and x^r. The marked part of the next ranking is the negative of the old score times p/2. If the old holder was marked, both the new winner and every runner-up have magnitude at least (p²/2)x^r and have opposite signs. This gives p² x^r for the gap. If the old holder was unmarked, the lead is at least (p/2)x^r. For r positive, p≤1/8. To attain the lower endpoints, keep trading the opening holder with the same other site. At every block boundary both sites have magnitude exactly p x^r by the overlap formula. After one more trade the two leading scores are opposite and of magnitude (p²/2)x^r. Unmarked scores are negative with greater absolute value. The first-trade exception follows by choosing two empty sites if possible. In all cases the sign score in the odd step is x times a pre-block value.

**Correction, 30 December UTC.** An earlier version of the table used numerator 1 in the final column for three and five trades. The [original integer data](metrics/pairwire_smooth_scale_001.csv) have numerator 2 in both rows. The earlier values were valid one-sided lower bounds, not the measured minima. The CSV, algorithm, exponents, and all fitted-model results are unchanged. The new independent [check](smoothwire_minimum.py) exposed both transcription errors. Its first run found exactly those two discrepancies. After correcting the display it checked all entries and 156 equality cases at six different sizes through 25 trades. Run `python -I -B smoothwire_minimum.py`.
