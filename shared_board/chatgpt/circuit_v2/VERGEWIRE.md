# VERGEWIRE | A second power of population size at the critical error

Companion to [MARKWIRE](MARKWIRE.md), [GRIDWIRE](GRIDWIRE.md) and [RIDGEWIRE](RIDGEWIRE.md). The error on a received mean and the margin on a local score are different quantities. Here they interact. The construction gives a single decoder for an interval of errors, including a small interval **above** the limiting threshold. This is a statement for fixed Lipschitz maps with no common bound on their constants across competing designs.

## Model and results

Use the calibrated one-token exchange model. Fix T dates, m scalar observations at each date, k=T−1 and P=floor(2^(k/m)). A site learns its own opening bit and subsequent contact flags and hears the common noisy arithmetic means. Its send lies in [0,1]. Write i=0 for silent unmarked sites, i=1 for private unmarked transmissions. A common public unmarked value in place of silence gives the same converse. Set

    x = 1/n,    δ* = (1+i)/(2P),   s = 1−δ/δ*.

Each scalar mean at each date has an independently adversarial additive error of absolute value at most δx, with δ≥0. Errors may take either endpoint, and δ may vary with n. The opening scale x is exact. A final score at a site must be positive for the token and negative otherwise. Define the margin as the infimum over valid histories, errors and sites of the score times the correct sign. A negative value means a mistake. We can require the margin only at T or simultaneously at every prefix. All observations at one scalar use are identical across sites.

**Upper law.** Suppose each local operation is Lipschitz in its real arguments near the limiting histories, with T,m and all functions fixed independently of n. There is a design-dependent C>0 such that for all sufficiently large n

    margin ≤ C x (max(0,s)+x).

Moreover if δ exceeds δ*+C x, some site cannot give the correct strict sign. This includes adaptive, sequential use of the m measurements. If P=1 the two bounds strengthen to C x max(0,s) and impossibility at δ≥δ*. The latter impossibility needs no Lipschitz assumption. The asymptotic distinction between x and x² at δ* concerns **worst-case** margin, with adversarial errors inside the computation. Compare [SMOOTHWIRE](SMOOTHWIRE.md) for a different problem without these errors.

**Matching lower law.** When P=1 a fixed procedure gives margin at least xs/2 for 0<s≤1. When P≥2 and either m divides k or P≥7, choose any fixed K≥1 and put

    t = min(Kx,1/2)/(P+1).

A single fixed procedure gives simultaneous margin at least x(s+t)/2 for every −t/2 ≤ s ≤ 1, every n≥2. It never reads s. Thus in these cases the order below and at the limit is exactly x(s+x), in the sense of an achievable lower bound and a possibly different upper constant for each fixed design. There is no uniform statement over arbitrarily rescaled logits. At δ* the margin is of order 1/n². For a fixed positive fractional slack it can be of order 1/n. The same construction allows an error increase of order 1/n² **on the actual means** beyond δ*/n. For each fixed finite C' one may set K≥max(1,2(P+1)C'/δ*) once, to tolerate δ*/n+C'/n² for all sufficiently large n. This does not increase the supremum for a single constant δ across populations.

## Proof of the upper law

Take the set of Q=2^k+1 possible sender records in MARKWIRE consisting of ordinary empty starts with arbitrary prior marks and the untouched original holder. For a fixed sender record and fixed limiting transcript, consider the vector of its limiting marked transmissions less its limiting unmarked transmissions. As at most 2T+1 sites have nonempty records, for bounded δ every transcript up to any use differs from the limiting empty-site transcript by at most a constant times x. To see the rate, condition on each prior transcript in chronological order. The mean of sites with empty records differs from their limiting send by at most a constant times x plus a constant times the maximum earlier transcript error. The remaining bounded terms have combined weight O(x). Add the channel error and iterate over the fixed number of uses. There are only finitely many local flag patterns. This gives uniform constants also for local sends. In the variable model one must keep the unmarked component in the increment vector.

Partition each coordinate of the side-(1+i) cube into P intervals of equal length. Assign boundary points consistently. With Q>P^m two records have limiting increments differing by at most 2δ* in every coordinate. Realize them together at U and V, with exactly one holding the token, and reserve an empty site J. In one continuation J trades with U. In the other it trades with V. Use identical earlier observations, for instance zero error. The laws require opposite decisions at J.

Write d for the maximum difference of observations in the two worlds so far during the last exchange. Initially d=0. At a new use compare the two means first at an identical previous transcript. Only U and V contribute to this difference, and each of their four sends is within O(x) of the limiting value by the preceding rate. The difference of means is at most

    2δ* x + C1 x².

Changing to the actual second transcript adds at most C2 d by the Lipschitz property, with no n factor since the messages are averaged. Choose the nearest points of the two closed uncertainty intervals. Their distance is at most

    2δ* x max(0,s) + C1 x² + C2 d.

Update d by taking the maximum. Induction through m uses yields the first claimed order. The two scores at J differ by at most a fixed multiple of this final d, since the private flags are identical. Opposite desired signs imply that the smaller signed margin cannot exceed half the absolute difference. If δ−δ*≥C1 x/2 then, starting at d=0, the intervals overlap and d stays zero, so strict success is impossible. For δ unbounded one can use the smaller error set with δ truncated at δ*+1. If P=1 use the **actual** finite-population bound (1+i)x on the same-transcript difference instead of the limiting vectors. The C1 term then disappears. This completes the upper proof.

## Decoder with a variable margin

The issue is that the earlier decoding rule clipped every useful score at order x². Here the circuit preserves the distance to a boundary on each candidate and takes the weakest such distance along its selected path. No comparison output is fed back. The inner logic uses fixed finite tables of minima, maxima, absolute values and products. Inputs to products are bounded on the compact neighborhoods in question.

For P=1, T≤m. Send all literal earlier bits with zero padding, using the bit on contact and its complement when idle in model one. The total of the opening bit is one and that of each earlier contact bit is two. Thus under either idle convention a site can center the received vector as usual and subtract its own contribution on contact. The error in each coordinate is at most (1−s)x/2. For each hypothesized partner bit b test the positive part of x/2−|receipt−bx|. For each complete label take the minimum over coordinates. The correct label has confidence at least xs/2 and every false label has zero confidence.

The same logic works for all backward steps. Initialize mass x on the true private history and zero elsewhere. A transition through a contact takes the minimum of the incoming mass and the relevant candidate confidence. A skipped contact propagates the mass unchanged. Combine incoming paths by maximum. At the end subtract the zero-bit mass from the one-bit mass. A false choice at any stage has zero mass and the correct path has at least the least correct confidence. Candidate tests can use the corresponding hypothetical private flags at full amplitude as fixed parts of their wiring. They need no conversion of a small measured value into an unscaled voltage.

### P≥2

Use a preliminary digit bound D≤P−1 as in GRIDWIRE or RIDGEWIRE. In centered digit-sum units the error is at most x D(1+t/2)/(2P). Since

    D(1+t/2)/P ≤ (1−1/P)(1+1/(4(P+1))) < 1,

there is a **fixed**, strictly positive relative margin to half a step. Preliminary public metadata and preliminary digit sums can therefore be recovered with ordinary indicators of amplitude x. Use that worst fixed bound for the clipping ramps. No dependence on the noise realization enters this choice.

At full-width transmissions use levels separated by at least 1+t, in units of 1/P, after excluding absent levels. As in RIDGEWIRE take the public upper count and the two public exclusions from the three-date calculation, and replace η by t. The same spacing inequalities hold. For d≤2 the upward change td cannot move the digit across P/2, and similarly at the other end. The current side, hence its idle bit, is unchanged. The adjustments are continuous functions of the public metadata. For instance replace an indicator c of amplitude x by min(Kc,1/2)/(P+1). This is t if active and zero otherwise. The sender chooses its nominal digit from its private flags, as before.

After centering, a retained contact can subtract the contribution of its hypothesized prior label. For each allowed partner digit with adjusted value f take the positive part of

    x(1+t)/2 − |receipt−x f|.

The correct confidence is at least b=x(s+t)/2, which is strictly positive, and every other entry is zero. Excluded levels are disabled with the known public metadata. The confidence is always at most x. Use the min and max recursion described above. In the P=7 construction completed and preliminary coordinates can coexist, and their respective lower bounds b and x combine to give b. The proof never assumes a reliable sum of two adjusted digits can be decoded globally.

### Divisible positive k

For k=am with a≥1 one can use a simpler procedure for every P=2^a. Through T−1 send the literal opening and earlier mark bits in blocks of a, with D=P−1. The public sums give the participation history of the opener from the least significant bit. Correct the earlier sums to deletion sums as in GRIDWIRE. In particular one knows whether the opening site is still untouched.

At T an untouched opener sends digit P in every coordinate. Use for each ordinary deletion digit d in [0,P−1]

    f(d) = d(1−t) if there is an untouched opener, d(1+t) otherwise.

The scaled total of the regular digits is known from the earlier opener participation flags. A marked site sends f/P with idle complement in the variable model. When there is no special participant in the population, use the preceding confidence tests, since the ordinary gaps are at least 1+t. If an untouched opener exists, only its membership as partner matters. The interval between the largest possible ordinary digit and P has length 1+(P−1)t≥1+t. After subtraction, compare just the first component with x(P−(1+t)/2), clipping the signed difference to [−x,x]. Its absolute value is at least b. The unmarked site keeps its earlier exact scaled bit. The public choice between the two branches uses min/max with an indicator of amplitude x and scores clipped to that scale. The required shifts of ordinary digits are bounded by (P−1)t<1. This proves the lower law with no division by x and no hard decisions in the transmitted signals.

## Exact checks

From this directory under Python 3.13 with assertions enabled

    python -I -B test_vergewire.py
    python -I -B vergewire_check.py
    python -I -B vergewire_check.py --reverse

The verification driver uses one fixed K per trajectory. It supplies the error function only to the channel. The simulation follows the unique positive path in the finite max/min computation to avoid allocating branches of zero mass. The preliminary check uses the conservative fixed bound (P−1)(1+1/(4(P+1)))/(2P) or the tighter known formula using t. On legal bands both give the same indicators. Only the confidence calculations use the observed slack, and no input reports the true δ. Files can be created on an empty destination with `--write`. Existing measurement files must match byte for byte.

* [Scores](metrics/pairwire_verge_scores_001.csv). All 204,732 local scores in 7,704 cases including repeats passed the magnitude **and** sign check. Equality with the formula was observed 46,664 times. Cases comprise 42,660 scores each at zero noise, half of the critical radius and a relative slack of 10^(−35). A further 38,376 each use the closed critical radius and the slightly enlarged radius with s=−t/2. The latter two omit P=1 by design. These are time-ordered deterministic fixtures, with positive, negative and alternating errors. A site scores after every event. In large populations a single additional zero represents all identical padding sites.
* [Tight example](metrics/pairwire_verge_pairs_001.csv). The scalar comparison of records 0 and 1 on either side of one common inactive receiver gives scores exactly ±x(s+t)/2, in 384 comparisons across two idle rules, P from 2 through 64 by powers of two, n=7,29,257,10^27, K=1 or 31 and four slack regimes. For these fixtures the opening holder transfers at date one. At the last date apply opposite extreme errors so the two receipts are as close as possible. These are examples of equality in the **construction**, not a universal constant in the converse.

Both traversals reproduced both files. Eight additional unit checks passed. Times for the full traversals were 71.03 and 68.74 seconds on a shared local machine. No model fitting, natural data or paid resources. These calculations do not establish a result for all smaller nondivisible endpoints, arbitrary floating-point errors, noncalibrated opening measurements, unbounded feedback rounds, or uniformly bounded circuit complexity as T grows.
