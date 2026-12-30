# TILTSIZE | A reverse Chernoff inequality in terms of the event probability

For the [protocol](TILTSIZE.md) the sharp bound when the reference law is a product depended on the number of coordinates and the masses of the lightest symbols. Here there is no dependence on the number of coordinates. This requires a hypothesis about the direction of the scores. We use a different proof. Write log for the natural logarithm and log₂ for the binary logarithm.

## 1. The tilted comparison

Let S be the sum of real functions of independent bits. Assume that at every bit a maximizing letter has probability at least 1/2. This includes all choices of S on fair bits. Remove deterministic sites. Take F to be S ≥ t or S > t, of probability p > 0. Put

    Z = E exp(b(S−t)),         W = E [1_F exp(b(S−t))],
    v = p/W,                  d = log₂(1/p).

**Theorem.** At every b ≥ 0,

    Z/W ≤ (1+v)^d.                                                  (1)

Consequently, writing C for the infimum of Z over b ≥ 0,

    C/p ≤ B(d) = min_{0<v≤1} (1+v)^d / v
               = 2^d                         for 0 ≤ d ≤ 2,
                 d (d/(d−1))^(d−1)           for d ≥ 2.               (2)

On n fair bits, if at least 2^(n−j) outcomes qualify, where j is an integer from 0 to n, the **sharp supremum** of C/p is B(j). For d > 2 equality in (2) on fair bits is possible only at an excluded level. F must be a face, and all its immediate outside neighbors must score exactly t. These conditions suffice. No assertion of pointwise sharpness at noninteger d is made.

For (2) observe that when some score exceeds t, W increases continuously from p to infinity, so every v in the stated interval can be prescribed. Since Z/p = (Z/W)/v we may minimize after (1). The derivative of the logarithm of the objective has sign (d−1)v−1. If the maximum equals t the event is closed, and C/p = 1 by taking b to infinity. The value with the level excluded is the limiting value of C divided by p as the threshold decreases to t from above. Indeed, each b gives a continuous upper bound and the infimum at t bounds the infima from above. For the lower limit restrict b to a compact interval using a positive score gap above t.

We first prove a two-variable inequality. The dimension in (1) is a logarithm of a probability, so the two children after a split need not reduce it by one or even both reduce it.

## 2. An integral for the difference between two logarithms

For c ≥ 0, 0 < v ≤ 1 put

    J(c,v) = log₂(1+c) log(1+v) − log(1+cv).

Using log(1+cv) = c ∫ from 0 to v of 1/(1+cu) du gives

    J(c,v) = c(1−c)/log(2) ∫_{0≤a≤v≤b≤1}
               (b−a) / [(1+a)(1+ca)(1+b)(1+cb)] da db.              (3)

To see the cancellation, split each integral over the unit interval at v. The contributions from the lower square cancel. On the two rectangles exchange the dummy variables in one term. The numerator after taking common denominators is (1−c)(b−a).

Thus J is positive for 0 < c,v < 1, zero at c = 0 or 1 or v = 1, and nonpositive for c ≥ 1. For 0 < c < 1 the function

    F(c,v) = J(c,v)/(cv)

is decreasing in v. Indeed set a = vt, 0 ≤ t ≤ 1 in (3). As v increases, the b interval shrinks and the integrand decreases at fixed t,b. In this proof F with arguments denotes this function, distinct from the event F.

### A change of variables

Suppose 0 < c < 1, 0 < h < 1, and u = (c+h)/(1−h) < 1. Define

    T(t) = (1−h)t/(1−ht).

For 0 < v < 1 we claim

    F(u,T(v)) ≤ [(1−u)/((1−c)(1−h))] F(c,v) < F(c,v).               (4)

The map T increases onto [0,1]. In the integral for F(u,T(v)) substitute T(a), T(b). The derivative is (1−h)/(1−ht)² and the transformed difference is

    T(b)−T(a) = (1−h)(b−a) / [(1−ha)(1−hb)].

Since 1+u T(t) = (1+ct)/(1−ht), the ratio of the transformed integrand including Jacobians to the original is (1−h)³ R(a)R(b), with

    R(t) = (1+t)/[(1−ht)(1+(1−2h)t)].

The factor (1+t)/(1+(1−2h)t) is increasing and at most 1/(1−h). Therefore R(a) ≤ 1/[(1−hv)(1−h)] and R(b) ≤ 1/(1−h)². Including the prefactor (1−u)v/[(1−c)T(v)] proves the first inequality in (4). The second follows from

    (1−c)(1−h)² − (1−c−2h) = 2ch+(1−c)h² > 0.

### Form used in the induction

Take 0 < p₁ < r ≤ 1/2 and 0 < v < 1. Here r is the original probability of the lower-score letter and p₁ is its probability conditioned on passing. Put c = (r−p₁)/(1−r), and suppose

    v p₁ ≤ s ≤ r−(r−p₁)v.                                           (5)

Then 0 < c < 1 and

    s J(c/p₁,v p₁/s) < J(c,v).                                      (6)

If c/p₁ ≥ 1 use (3) directly. Otherwise choose h = (r−p₁)/r. Then c/p₁ = (c+h)/(1−h), and (5) gives 1 ≥ v p₁/s ≥ T(v). By monotonicity and (4),

    s J(c/p₁, v p₁/s) = cv F(c/p₁,v p₁/s)
                       ≤ cv F(c/p₁,T(v)) < cv F(c,v).

This proves (6). At p₁ = r, c = 0 and both sides are zero. At v = 1, s = p₁ and both are also zero.

## 3. Proof by induction

With no sites the event has probability one and (1) holds. If b = 0 or p = 1, equality also holds. If v = 1, all passing weights are one, all outside weights are at most one, and Z/W ≤ 1/p. Thus assume v < 1. Split a bit into a higher score with probability 1−r and a lower score with probability r ≤ 1/2. In a tie choose the latter as the less probable. Index the sections by 0 and 1 respectively.

Use **joint** masses Wᵢ,Zᵢ including the bit's probability, and let pᵢ be the bit probabilities conditional on passing under the original law. Set

    s = W₁/W,         θ = Z₁/Z,        s₀ = 1−s,     s₁ = s.

Under either law the remaining coordinates have the same distribution conditional on either value of this bit. The lower-score section is contained in the higher-score one. It follows that p₁ ≤ r and s ≤ θ. The weight at a fixed remainder with bit 1 is q times that with bit 0, before including the probability of the bit, for a fixed 0 < q ≤ 1. Thus Z₁/Z₀ = q r/(1−r).

On the difference between the two sections, the higher-score weight is at least one and the lower-score weight at most one. The original probability of the remainders in this difference is

    p [(1−p₁)/(1−r) − p₁/r] = p (r−p₁)/(r(1−r)).

Comparing W₀/(1−r) and W₁/r on the common section first and then on this difference yields

    W₀/(1−r) − W₁/r ≥ p (r−p₁)/(r(1−r)),
    q r W₀/(1−r) − W₁ ≤ p (r−p₁)/(1−r) = p c.

The first proves the upper bound on s in (5). The lower follows from W₁ ≥ p p₁. The second proves

    s ≤ θ ≤ (s+vc)/(1+vc).

The divergence D(s | θ) of these two Bernoulli laws increases as θ increases from s. Evaluating at the upper endpoint gives

    D(s | θ) ≤ log(1+vc) − s log(1+vc/s),                            (7)

with the last term understood as zero if s = 0. The chain identity, obtained simply by expanding the right side, is

    log(Z/W) = D(s | θ) + ∑ᵢ sᵢ log(Zᵢ/Wᵢ),                         (8)

where empty sections are omitted.

When p₁ = 0, the surviving section has passing probability p/(1−r), hence parameter d₀ = d−log₂(1+c) ≥ 0 and v₀ = v. Applying induction in (8) and (7) gives

    log(Z/W) ≤ log(1+vc) + d₀ log(1+v)
             = d log(1+v) − J(c,v) ≤ d log(1+v).

Here c = r/(1−r) ≤ 1. Otherwise both sections are nonempty and their parameters are

    d₀ = d−log₂(1+c),          d₁ = d₀+log₂(1+c/p₁),
    vᵢ = p pᵢ/Wᵢ = v pᵢ/sᵢ.

Use induction on each section with the bit's score subtracted from the threshold. Concavity gives ∑ᵢ sᵢ log(1+vᵢ) ≤ log(1+v), and d₀ ≥ 0. Equations (7) and (8) yield

    log(Z/W) ≤ log(1+vc) − s log(1+vc/s)
                  + d₀ log(1+v) + s log₂(1+c/p₁) log(1+vp₁/s)
              = d log(1+v) + s J(c/p₁,vp₁/s) − J(c,v)
              ≤ d log(1+v).

The last step uses (6) or equality at p₁ = r. This proves (1).

## 4. Sharpness and faces

The bound B(d) increases strictly with d. For n fair bits require d ≤ j as in the theorem. Set j of the losses to one, the rest to zero, and exclude the level with exactly one loss. The passing event is a face with 2^(n−j) members. The ratio to minimize is (1+z)^j/z for z = exp(−b). This gives B(j), including the endpoints j = 0,1,2. Take limits of closed cuts as above.

For a fair cube, if an event is not a face, some bit has both letters present but unequal section sizes. In fact if both letters are present with equal sections in size, nesting forces identical sections and the bit can be dropped. If all the remaining bits are fixed, the event is a face. Choose the unequal split first. Now 0 < p₁ < r, so (6) and thus (1) are strict at every 0 < v < 1. If d > 2 the minimizing v = 1/(d−1) in (2) is interior. If all passing scores equal t, the optimized ratio is one. Otherwise this v can be prescribed, proving the strict assertion in (2).

For a face with d > 2, a bit taking both values has p₁ = r, d₀ = d₁ = d. Its Jensen step is strict for v < 1 unless v₀ = v₁, forcing equal scores for the two letters. Thus equality in (2) requires all free bits to have equal scores. Suppress those bits, leaving a singleton with excess g > 0. Each change costs at least g, and any greater cost makes the product strictly smaller than (1+z)^d/z at z = exp(−bg) = 1/(d−1). Therefore all these losses must be equal to g. For the closed event such neighbors would qualify. Conversely the equal-loss example gives equality at the excluded level.

The bias hypothesis cannot be dropped for the general claim. Give two independent bits the maximizing letter with probability 1/16 each. For the intersection p = 1/256, d = 8. With unit losses at the excluded level the exact optimized ratio is min (1+15z)²/z = 60, whereas B(8) < 21. This does not contradict the product estimate for arbitrary reference laws, which gives 60 in this example.

## 5. A dimension-free estimate for halfspace depth

For a target y in the cube, let α(y) be the smallest probability of a closed halfspace through y under the uniform vertex law. Use I(y) = sup over vectors h of h·y − log E exp(h·X). Thus exp(−I(y)) is the infimum of the exponential means centered at y over all directions. In particular it is at most C for the direction of a least-mass cut. Setting d = log₂(1/α(y)) gives

    α(y) ≤ exp(−I(y)) ≤ α(y) B(d).                                   (9)

The left side follows from Markov's inequality in each direction. Put g(d) = d log 2 − log B(d). The function vanishes up to 2, increases strictly from 2 onwards, and tends to infinity. Indeed its derivative above 2 is log(2(d−1)/d). If D(I) is its inverse on [2,∞), then

    α(y) ≥ 2^(−D(I(y))),      exp(−I(y))/α(y) ≤ B(D(I(y))).

As I grows, D(I) is asymptotic to I/log 2, since log B(d) = log d + 1 + o(1). Thus the last upper bound is asymptotic to (e/log 2) I. This constant cannot decrease. Use j active bits, each with target coordinate 1−(1−ε)/j, and set any remaining coordinates to 1/2. For j ≥ 2 and 0 < ε < 1 a cut in the sum of the active bits has passing probability 2^(−j). The transform equals j times the relative entropy of that one coordinate from the fair law, by factorization. As ε tends to zero, exp(−I) tends to 2^(−j) B(j). On a cube of exactly j bits the depth equals 2^(−j) because the point is inside the hull and the cut isolates one vertex. This proves sharpness in the limit at every j ≥ 2 and gives the leading constant by subsequently letting j increase.

This pointwise assertion refers to the **uniform vertex law**, not continuous volume on the cube. It also concerns probability at a specified target, not its distribution when the target is drawn at random. The [general product and depth comparison](TILTMASS_PROOF.md) and [sampling without replacement](TILTSUM_PROOF.md) use different hypotheses.
