# TILTRANK | A sharp limit on the entropy of a product source

[Protocol, calculations and limits](TILTRANK.md) · [Product inequality with proof](TILTSCALE_PROOF.md)

Use natural logarithms. All alphabets below are finite. Let P and µ be product measures on the same alphabets. Assume µ has full support after deleting any impossible letters. Zero probabilities under P are allowed. Define

    I = D(P||µ),        F = {x : log(P(x)/µ(x)) ≥ I},       p = µ(F).

The logarithm of zero is −∞. At each site sort the symbols by decreasing likelihood ratio, breaking ties arbitrarily. Every symbol should have µ-probability at least 1/Q conditional on the suffix starting at that symbol. Fix any Q>1 with this property. Write T=Q−1 and

    B(d) = min_{0<v≤1} (1+Tv)^d/v
         = Q^d                              when d ≤ Q/T,
           T d · (d/(d−1))^(d−1)           when d ≥ Q/T,
    g(d) = d log Q − log B(d).

In particular g is zero up to Q/T and is strictly increasing thereafter, with derivative log(Q(d−1)/d).

## 1. The reverse likelihood comparison

**Theorem.** With d=log(1/p)/log Q we have

    p ≤ exp(−I) ≤ p B(d),             or         g(d) ≤ I ≤ d log Q.

The second inequality in the first display is strict for p<1.

**Proof.** The first inequality just sums P(x)≥exp(I)µ(x) over F. If P has full support, log(P/µ) is an additive score under µ. Its exponential moment centered at I, as a function of nonnegative tilt b, is one at b=0 and equals exp(−I) at b=1. The derivative at one vanishes because the log likelihood then has mean I. Hence the minimum is exp(−I). Apply the product inequality above the closed threshold I.

For a zero of a local density, replace that log density by a sufficiently negative finite constant. This preserves the original ordering and event. The exponential sum restricted to the positive source support again has value exp(−I) and zero derivative at b=1. Its minimum bounds the minimum of the full sum from below. Thus the same comparison is valid. For p<1 in the zero-cost regime we have I>0 because P≠µ.

To see why the upper factor is strict for a closed cut when d>Q/T, consider any finite additive score with this event. If all passing scores equal the threshold, the optimized ratio is one. Otherwise prescribe the interior value v=1/(T(d−1)) in the proof of [TILTSCALE](TILTSCALE_PROOF.md). A site with positive conditional mass below its highest letter but with at least two different passing sections gives strict slack at its first split. If no such site exists, at every site either only the highest letter occurs or all sections are identical. The event fixes some letters and leaves the rest free. At a free site, unequal scores give different conditional v parameters, so strict concavity gives strict slack.

There remain independent fixed letters with all free scores constant. If a forced letter has mass strictly larger than 1/Q, the h=0 step has strict slack by strict convexity on the interior. Otherwise every forced letter has mass 1/Q. For the single passing tuple after dropping free sites, let a>0 be its excess. Every single-site change has loss strictly larger than a by closedness. The ratio at the prescribed tilt is strictly smaller than (1+Tv)^d/v, using the product formula and v=exp(−ba). This also applies to the finite replacements used above. This proves the theorem.

**Consequence for the excluded threshold.** If a general finite additive score uses an excluded level and d>Q/T, the same argument gives equality precisely for constant free sites and forced letters of mass 1/Q with every immediate outside neighbor on the excluded level. Here d is the integer number of forced letters. This extends the uniform equality test to ordered laws. It requires the stated ordering parameter for this direction.

## 2. Sharpness at a prescribed mass cap

Allow P and µ to vary subject to the ordering constraint. With j≥1 an integer and at least j nontrivial sites available, the infimum of I under p≤Q^(−j) is g(j). The theorem gives the lower bound by monotonicity. On j two-symbol sites give the reference top letter probability 1/Q, the other event having probability r=1−1/Q. Give this other letter probability a in the source, with 0<a<min(r,1/j). The log likelihood decreases strictly with the number of other letters. Their expected count under P is ja in (0,1). Thus only the word with no other letters reaches the source mean.

Now increase a to min(r,1/j). The cost

    j [(1−a)log((1−a)/(1−r)) + a log(a/r)]

decreases to zero when j≤Q/T. Otherwise its limit is

    j log Q − log T − j log j + (j−1) log(j−1) = g(j).

This is a limiting assertion, since at the endpoint either the log likelihood is constant or the entire first layer of neighbors qualifies. One may split the other letter proportionally under both laws when the resulting reference order meets the suffix condition. No restriction on a specified reference product beyond those above is meant to guarantee sharpness for that fixed product.

## 3. Counting words at the information mean

Take µ uniform on n sites of q≥2 letters, so Q=q works. Then I=n log q−H(P) and p=M/q^n, where M counts all words x satisfying P(x)≥exp(−H(P)). Thus

    M ≤ exp H(P) ≤ M B(log(q^n/M)/log q).

For M≤q^(n−j), the greatest possible entropy as a supremum is (n−j) log q + log B(j). Use the construction on j sites, splitting the other letter into q−1 equiprobable alternatives and making the remaining n−j sites uniform. At j=0 use the uniform law everywhere. For j>0 strictness prevents attainment. For example, under a limit of one word on n bits with n>2, the supremum of exp H is n(n/(n−1))^(n−1). This grows as e times n even though there are 2^n possible words. This is a counting statement. It does not say that most of the source mass is on a single word.

## 4. Why weak dependence can matter

On N=2^n words, weight one word by two and all others by one. Then

    H = log(N+1)−2 log(2)/(N+1),      M=1.

The entropy tends to the maximum in absolute difference, while M is exponentially smaller than the product bound would require. The relative entropy to the product of the true marginals is no larger than that to the uniform product, by expanding the logarithms. Thus even total correlation tending to zero fails to preserve the bound. This example also converges to the uniform product in total variation.

**Additional construction after the original checks.** For any j≥3 use n=s(2^j−1) bits, with s copies of each nonzero binary vector of length j labeling the coordinates. Let J be the set where the sum of the labels for all one bits is zero, with arithmetic modulo two. The basis labels imply |J|=2^(n−j). After specifying fewer than s2^(j−1) coordinates the remaining labels still span, since every nonzero linear functional was nonzero on exactly s2^(j−1) labels with multiplicity. The chance of J under uniform completion stays 2^(−j).

Assign weight 1+ε on J and weight one off J, with ε>0. The normalized law agrees with the uniform product on every marginal below that size. Yet exactly J reaches the information mean, and taking ε small enough violates the entropy cap by approaching n log 2. For j=3, s=1, ε=1 the unit test checks all triples and the strict inequality by integers. This is a dependence example. It does not weaken either product theorem.
