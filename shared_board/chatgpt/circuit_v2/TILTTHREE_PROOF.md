# TILTTHREE | A three-family law for binary product entropy

A research proof for [the proposed comparison](TILTTHREE.md). This addresses the unrestricted growth of the count relative to word length. The [linear-count argument](TILTSTAIR_PROOF.md) gives an earlier special case and an explicit finite criterion. The present argument is independent of it except for the elementary reduction, which we repeat. No numerical threshold for the onset of the general theorem is claimed.

## 1. Two formulations

Let the n bits be independent with arbitrary biases. Write H for Shannon entropy in nats and count the words of probability at least exp(−H). In particular all ties count. Let U be the supremum of exp H over sources with count at most M. Write

    r=floor(log₂ M),    R=2^r,    d=n−r.

Only d tends to infinity. Neither r nor M/n is assumed bounded. All estimates along sequences below apply to triangular arrays. A second quantity uses costs x_i≥0. On subsets J let c(J)=sum_{i in J} x_i and define

    F={J : c(J)<1},    m=|F|,    Z(t)=∏_i (1+exp(−t x_i)),
    V(x)=inf_{t≥0} exp(t) Z(t).

Here the cut is **strict**. Let V* be the supremum of V(x) over costs with m≤M. It is the corresponding extremum of a one-sided exponential bound for a uniform random subset, multiplied by 2^n.

For each b=0,...,r put h=n−b, Q=floor(M/2^b). Take b zero costs. The three families on the remaining h coordinates are as follows.

1. Use only costs one. It suffices to take b=r.
2. Put a=min(h,Q−1) costs equal to 1/2, all others one.
3. Use the largest a≤h with 1+a+C(a,2)≤Q. Take a costs of 1/3 and z=min(h−a,Q−1−a−C(a,2)) costs of 2/3, with all others one. Here C denotes a binomial coefficient.

Denote their values of V by B(k,b), k=1,2,3. In family 3 a cost of 2/3 can pass by itself, but cannot pass together with a cost of 1/3. Thus the count is 2^b times 1+a+C(a,2)+z. All three constructions respect the cap.

**Theorem 1.** There is an absolute integer d₀ such that whenever d≥d₀,

    U = V* = max B(k,b).

This is equality of suprema. It does not specify the first valid d, require all maximizing sequences to agree or imply that the limiting law itself is a maximizer.

**Theorem 2.** Define

    C_k = (k−1)! e^(k−1)/k^k,       v(k,b)=(k−1)! M/(2^b d^(k−1)),
    A(k,v)=C_k min(1/v, v^(1/(k−1)))       (k=2,3).

Uniformly as d tends to infinity,

    U/(e d M) = max { R/M, max_{k=2,3 and b≥0 integer} A(k,v(k,b)) } + o(1).

The same holds for V*. Each family can give a strict advantage. The third is needed even for M of order n².

### Reduction and lower bounds

Select a most probable symbol at each site and call its cost zero. The other cost is the log of the odds in favor of the first. For a forced bit replace infinite cost by a finite cost greater than the expected total. On the support, information minus its mean equals cost minus its mean. Use a cutoff strictly above the expected cost and below every larger cost. Such a larger cost exists for a proper cap, including after the replacement. Divide by this cutoff to obtain x. The strictly passing words are exactly the qualifying words of the source and E c<1. Nonnegativity of relative entropy against the law proportional to exp(−t c) gives

    H ≤ log Z(t)+t E c ≤ log Z(t)+t.

In particular U≤V*. Conversely on any of the proposed constructions with d≥7, the minimizing t is positive. Indeed the mean cost at zero tilt is at least h/6>1 and decreases strictly to zero. At the minimizing t the mean cost is one. Increase t slightly. The product law proportional to exp(−t c) now qualifies precisely the words of cost below one, and exp H tends to B(k,b). This explains the different tie conventions. For family 1 the value at b=r is

    F₁=R d (d/(d−1))^(d−1) = (1+o(1)) e d R.

Larger b gives a larger value in this family by replacing a cost of one by zero.

For k=2,3 and v in a compact subinterval of (0,∞), b is eventually ≤r, h=d+O(log d) and

    a/d = min(1,v^(1/(k−1))) + o(1).

Indeed this follows by choosing a from the counts. Put y=exp(−t/k) at the minimizing tilt. The expected sum of the integer costs k x_i must equal k. Its a terms of size one contribute a y/(1+y), so y≤k/(a−k). The rest contribute O(h y²). Hence y=(k+o(1))/a and

    B(k,b)=(1+o(1)) 2^b (e a/k)^k.                                           (1)

This proves the required leading lower estimates. Values of v approaching zero or infinity have A tending to zero and are irrelevant relative to the face, which has limiting normalized value at least 1/2 in the sense of a lower limit.

## 2. Localizing a competitive array

Consider any sequence d→∞ with m≤M and

    V(x) ≥ (1−o(1)) max B(k,b).

It suffices to treat such sequences both for the leading upper bound and for ruling out a strict violation of the exact assertion. Throughout the proof a further subsequence can be taken to realize limits. For the exact assertion one would begin with strict violations at every index of the sequence.

Choose t by making the probability of F equal to 1/2 under the product law proportional to exp(−t c). At t=0 this probability is at most 2^(1−d), and it tends to one, increasing strictly since costs on F are lower than those off F. Write

    w_i=t x_i,       p_i=1/(1+exp(w_i)),    X_i independent Bernoulli(p_i),
    Y=sum w_i X_i,   μ=E Y,   σ²=Var Y,      L=log d,      Π=exp(t) Z(t).

Then F is the event Y<t. At this tilt and every other tilt the unnormalized exponential sum is at least V(x), hence at least c₀ M d for some absolute c₀>0. In particular

    E[exp(Y−t) 1_F]=m/Π=O(1/d).                                             (2)

Two consequences will be used repeatedly.

* For any fixed ε>0, probability in the interval [t−(1−ε)L,t) is O(d^(−ε)).
* Write E_i for the event X_i=1, Y≥t and Y−w_i<t. The map clearing bit i sends its points injectively into F. Each point of E_i has mass at most 1/Π, so Pr(E_i)≤m/Π. This bound holds for each specified i. The E_i need not be disjoint.

The first consequence forces an empty open interval immediately below the threshold in any weak limit at scale L. To exploit it we must show tightness at this scale even when n is arbitrarily large compared with d.

## 3. A variance bound independent of n

Write H_t=μ+log Z(t) for entropy at this tilt and D=n log 2−H_t. At one coordinate the entropy deficit at odds parameter w has derivative w p(w)(1−p(w)). The variance factor p(w)(1−p(w)) decreases for w≥0. Integration gives twice the deficit at least w² p(w)(1−p(w)). Therefore

    σ² ≤ 2D,    D ≤ d log 2 + |t−μ| + O(1),    |t−μ|≤√2 σ.

The middle estimate uses log Π=H_t+t−μ and Π≥c₀ M d. The last uses half the probability on each side. Thus σ=O(√d), and only O(d) coordinates have w_i≥1, since each costs a fixed positive entropy deficit.

### 3.1. Bounded increments

Let σ_s be the standard deviation of the sum over w_i<1. Along any sequence with σ→∞ we have σ_s=o(σ). Otherwise take a subsequence with σ_s≥c σ for c>0. Condition on the other terms being within 2σ of their own mean, an event of probability at least 3/4. For every such realization the remaining threshold lies within (2+√2)/c standard deviations of the small sum's mean.

Use the independent-summand Berry–Esseen inequality on that small sum. Its centered terms are bounded by one in absolute value, so the sum of third absolute moments is at most σ_s². The uniform normal error is at most a constant divided by σ_s, also for left limits. On the bounded standardized interval enlarged by one the normal density has a fixed positive minimum. Choosing a sufficiently large fixed length J, and then taking σ_s≥J, gives conditional probability at least a positive constant divided by σ_s in [t−J,t). This follows by subtracting the two endpoint errors from the normal mass. The contribution to (2) is at least a positive constant times exp(−J)/√d, impossible. No assumption of a density for the original sum was made.

### 3.2. The larger increments

By conditioning on the other bits,

    −Cov(X_i,1_F) = (1−p_i) Pr(E_i).

For w_i≥1 each weighted term is at most w_i min(O(1/d),exp(−w_i))=O(L/d), by splitting at L. The O(d) such terms sum to O(L). The small sum contributes at most σ_s/2 by Cauchy–Schwarz. Since F has probability 1/2,

    E|Y−t| = −2 Cov(Y,1_F) = O(L)+O(σ_s).

If σ/L were unbounded, along a subsequence E|Y−μ| would thus be o(σ). Discard the centered terms with w_i>2L. Their total variance is O(L²/d), by monotonicity of w² exp(−w) in this range and the O(d) count. The remaining centered sum has variance s² asymptotic to σ² and fourth moment at most 3s⁴+4L²s² by expanding and using independence. Its first absolute moment is at least s³ divided by the square root of this fourth moment, by interpolation. This contradicts o(σ). We have proved σ=O(L). In particular (Y−t)/L is tight.

## 4. The gap forces a single jump size

Take a weak limit of U_d=(Y−t)/L. Passing further to a subsequence is implicit below. By (2) the limit has no mass in (−1,0). Exactly half its mass is at or below −1 and half at or above 0, as seen by evaluating the distribution function anywhere in the open gap.

### 4.1. No intermediate jumps

For each fixed ε in (0,1/2),

    sum_{εL≤w_i≤(1−ε)L} p_i = o(1).                                          (3)

The sum is bounded by the variance estimate, since p_i≤1/2. If it did not tend to zero, take a subsequence with a nonzero weak limit of the finite measures with mass p_i at w_i/L in this compact interval. The contribution of these bits, without centering, converges to a compound Poisson sum with this jump measure. Indeed the log of the characteristic function differs from sum p_i(exp(i s w_i/L)−1) by O(sum p_i²) for each fixed real s, and the largest p_i here tends to zero. The rest of U_d, including the translation, is independent and tight, so we obtain a convolution in the limit.

The compound Poisson term is nonnegative. The other term must have a negative support point x since the total has negative mass. Any jump size v in the support of the jump measure gives all points x+jv, j=0,1,... in the support of the total. For each finite j one may take exactly j jumps in arbitrarily small neighborhoods of v. Since 0<v<1 at least one point lies in (−1,0), a contradiction.

Above (1+ε)L the sum of p_i and the sum of (w_i/L)² p_i are o(1) by the O(d) count and the exponential tail. Split at L/2 and call the coordinates on or above this boundary large. Write N for their number of successes. The sum of their p_i is bounded and tends, on a subsequence, to λ≥0. The same characteristic function argument gives

    N ⇒ Poisson(λ),       sum_{large} w_i X_i / L = N + o_P(1).

The last assertion follows by (3), the tail estimate and then letting ε tend to zero. All individual probabilities in this group tend to zero uniformly.

### 4.2. The rest cannot have Gaussian fluctuations on this scale

For the smaller terms let Y₀ be their sum and μ₀ its mean. Var(Y₀)/L² tends to zero. Otherwise pass to a positive limit of that ratio. The normalized centered terms (w_i/L)(X_i−p_i) satisfy the Lindeberg condition, since for each ε>0 the total scaled variance on w_i≥εL in this smaller group vanishes by (3). A nondegenerate normal term in the limit, independent of the large terms, rules out any gap. Here the translations (μ₀−t)/L are bounded by Section 3 and the bounded scaled mean of the large sum. This proves the assertion.

Consequently every subsequential limit under consideration has the form Poisson(λ)−k where k is a limit of (t−μ₀)/L. The two halves require λ>0 and k>0. Since the Poisson law charges every nonnegative integer, a noninteger k would put an atom in the open gap. Thus k is a positive integer. Furthermore

    Pr(F differs from {N<k}) → 0.                                              (4)

Away from N=k this follows from U_d−(N−k)→0 in probability. At N=k, a negative value of U_d close to zero has negligible probability by (2). This argument does not discard any limiting mass at either endpoint of the gap.

## 5. Recovering the unscaled offsets

### 5.1. Tightness on the large coordinates

For large coordinates put u_i=w_i−L. Let ν_d put mass p_i at u_i, of total mass tending to λ. These measures are tight on the real line. Above J>0 the mass is O(exp(−J)) by the O(d) count. Below −J the number of indices is O(d exp(−J)), since each p_i≥exp(J)/(2d). For the latter set I, uniformly in i,

    Pr(N=k, X_i=1) ≥ c p_i

for some c>0. Indeed deleting a single bit changes the count law by at most its individual probability, and the limiting probability at k−1 is positive. A realization on the left belongs to E_i unless it belongs to F or clearing that bit leaves it outside F. When summed over I, the first exception is bounded by k Pr(N=k,F). The second is at most

    sum_{i in I} [p_i/(1−p_i)] Pr(N=k−1,F complement).

These two errors are o(1) by (4). By Section 2, sum over I of Pr(E_i) is O(exp(−J)), which proves tightness. Write ν for a weak limit with mass λ.

Conditional on N=j fixed, the offsets of the selected bits in random order converge jointly to independent samples from ν/λ. To check this, draw j indices independently with masses proportional to p_i/(1−p_i). Conditioning the draws to be distinct gives exactly the required distribution. Repeats have probability o(1) and replacing the odds by probabilities changes the normalized measure by o(1) in total variation.

### 5.2. Tightness below the large coordinates

Put W_d=Y₀−(t−kL), independent of all large terms. This is tight. Conditional on N=k, whose probability stays positive, W_d plus the selected offsets is nonnegative with probability tending to one by (4). This controls the lower tail. Conditional on N=k−1 the event F has probability tending to one and on it

    d exp(Y−t) = exp(W_d + sum of the selected offsets).

Its expectation restricted to that event is bounded by (2) after conditioning. Markov's inequality and tightness of the offsets control the upper tail. Pass to a limit W. The N=k observation gives

    W + U₁ + ... + U_k ≥ 0   almost surely,   U_i independent with law ν/λ,

where W is independent of all the U_i. In particular θ=inf supp ν is finite and W≥−kθ almost surely. This follows by taking independent values arbitrarily near their lower ends, or arbitrarily negative values if an end were unbounded below.

### 5.3. A bounded background and finitely many exceptions

Tightness implies that the characteristic functions of W_d are bounded away from zero in a fixed neighborhood of zero. Indeed first truncate the variables to a common high-probability interval and then take the frequency sufficiently small. By independence their squared moduli at frequency s are

    ∏_{w_i<L/2} [1−2p_i(1−p_i)(1−cos(s w_i))].

Take negative logarithms, bound −log(1−z) below by z, and average over [0,c] for a sufficiently small fixed c. The factor 1−sin(c w)/(c w), defined to be zero at w=0, is bounded below by a positive constant times min(w²,1). We conclude

    sum_{w_i<1} w_i² = O(1),       sum_{1≤w_i<L/2} p_i = O(1).                   (5)

Call the latter group medium. The probability that none of it fires is bounded below by a positive constant since p_i≤1/2. The sum on w_i<1 has bounded variance, so its mean differs from t−kL by O(1), by independence and tightness of W_d. In fact the **number** of medium coordinates is bounded. Consider the joint events

* N=k−1 with bounded selected offsets,
* the sum on w_i<1 within a fixed constant of its mean,
* just the medium coordinate i firing among the medium coordinates.

For fixed sufficiently large bounds the probability is at least c₁ p_i for some c₁>0. On each event Y−t=−L+w_i+O(1)<0 eventually, so its contribution to d times (2) is bounded below by a positive constant independent of i. These events are disjoint over i. This proves the count bound.

Pass to a subsequence so the medium count is constant and each medium weight is either bounded or tends to infinity. Add all bounded medium coordinates to the w_i<1 group to form the background G, of size b. The others are exceptions, finitely many with diverging weights, and vanish in probability in Y₀. Put T=sum_G w_i. We have

    sum_G w_i²=O(1),  t−kL−T/2=O(1),  W_G=sum_G w_i X_i−(t−kL) ⇒ W.           (6)

For the middle assertion use |p_i−1/2|≤w_i/4. Under independent *uniform* bits the background sum is also tight around T/2, by its variance. This distinction between the two measures is important for counting.

### 5.4. How many large coordinates?

We have log Π=log M+O(L). The lower bound is immediate. For the upper bound, (4) and convergence of U_d−(N−k) to zero in probability give a positive probability of F with Y−t≥−2L on N=k−1. Thus m/Π≥c₂ d^−2 by (2), and m≤M. Hence D=d log 2+O(L), using |t−μ|=O(L). In G the entropy deficit is at most sum_G w_i²/8, by integrating the derivative from Section 3. The finitely many exceptions contribute O(1). Each large coordinate contributes log 2−o(1) uniformly. Their count is therefore (1+o(1))d and h=n−b is asymptotic to d.

## 6. Leading value and the shape of near maximizers

### 6.1. The cost of an active fraction

Put ρ=∫exp(u) dν(u). It is positive and at most one, since

    ∫exp(u) dν_d(u) = (number of large coordinates − E N)/d → 1.

On any bounded interval with endpoints not charged by ν, the number of large coordinates in that interval of offsets, divided by d, tends to the integral there against exp(u)dν(u). Select k−1 distinct such coordinates and no other nonbackground coordinates. All but o(1) of the uniform background assignments pass, by (6) and a margin L+O(1). First letting d grow and then increasing the interval gives

    liminf [(k−1)! M/(2^b d^(k−1))] ≥ ρ^(k−1).                               (7)

In particular b≤r eventually if k≥2 and b=r−O(log d) whenever the ratio on the left has a positive finite limit.

For k=1 the estimate needs an integer refinement, since M could be a single word below 2^b. In fact M≥2^b eventually. Choose one large coordinate with w_i=L+O(1), which exists since the limiting measure has positive mass. For each failing background subset of cost at least t in the w scale, take its complement in G and add this one fixed coordinate. The result has cost at most T−t+L+O(1)<t by (6), and the operation is injective. These additional passes are disjoint from all passing background subsets. Thus b≤r in this case as well.

### 6.2. Moving away from the half-probability tilt

The product on G gives the identity

    E exp(W_G) = exp(−t+kL) 2^b / ∏_G (1+exp(−w_i)).

These expectations converge to E exp(W). In fact for any fixed real z the centered sums on G have uniformly bounded exponential moments at z. The centered log moment generating function for one term starts at zero with derivative zero and second derivative bounded by w_i²/4 at every argument. Use (6) and integrate twice. The bounded differences of means in (6) permit the indicated translation. This also proves uniform integrability for any fixed exponential by taking twice the exponent. The exceptions have product tending to one, and on the large group sum of −log(1−p_i) tends to λ. It follows that

    Π/(2^b d^k) → exp(λ) / E exp(W).                                          (8)

For any fixed real s use instead t'=t(1+s/L)>0 for all large d. The ratio of exp(t')Z(t') to Π equals

    E exp(−s (Y−t)/L) → exp(s k + λ(exp(−s)−1)).                             (9)

For clarity, the background contribution after translation follows from the moment bound just proved. The O(1) exceptions have negligible p_i and w_i/L≤1/2. For large coordinates up to 2L, expand log(1+p_i(exp(−s w_i/L)−1)). The error summed is O_s(sum p_i²)=o(1), and (3) with the upper tail estimate leaves λ(exp(−s)−1). Above 2L the total absolute contribution is O_s(d exp(−2L(1−|s|/L)))=o(1). This proves (9) also for negative s.

Choose s=log(λ/k). By the infimum in V, equations (8) and (9) imply

    limsup V/(2^b d^k) ≤ (e λ/k)^k / E exp(W)
                         ≤ (e λ exp(θ)/k)^k
                         ≤ (e ρ/k)^k.                                        (10)

The two inequalities on the right use W≥−kθ and ρ≥λ exp(θ). Equality throughout forces W=−kθ almost surely and ν to be the point mass of weight λ at θ.

### 6.3. Why a fourth family cannot compete

The normalized lower limit of V/(e d M) is at least 1/2 by competition with family 1. Equations (7) and (10) therefore imply, on taking a limit v of the ratio on the left of (7),

    1/2 ≤ liminf V/(e d M) ≤ limsup V/(e d M) ≤ C_k ρ^k/v ≤ C_k ρ ≤ C_k.       (11)

In particular v is finite and positive. Since C₄=6e³/256<1/2, k≤3. Indeed C_(k+1)/C_k=e(k/(k+1))^(k+1)<1. For k=1, (10) compared with F₁ forces b=r eventually and ρ=1, since b≤r. For k=2,3, (7) and ρ≤1 give ρ≤min(1,v^(1/(k−1))). The construction (1) at the same b matches the resulting upper bound. This proves Theorem 2 by the subsequence criterion, taking competitors arbitrarily close to V* if needed. It also forces equality in (10) and ρ=min(1,v^(1/(k−1))) in these two cases. The use of the same b avoids assuming in advance where the integer maximum occurs.

In particular the face wins to leading order for a power of two. Family 2 has a strict leading advantage for M=2^j−1 and d=M as j tends to infinity. Family 3 is then limited to at most the face to leading order. For M=2^(2j)−1 and d nearest to √2 times 2^j, v(3,0) tends to one, and the best dyadic argument for k=2 gives a factor tending to 1/√2. Here C₃=2e²/27 exceeds both 1/2 and C₂/√2. To see these examples also distinguish the finite families, apply expansion (1) when v has a finite positive limit, and bound the two other regimes separately. For v→∞ use the all-1/k bound O(2^b h^k) and h=d+O(log d + log v). For v→0 a separate bound is needed and is given below.

### 6.4. A boundary qualification about examples

Family 2 at v→0 can itself approach family 1 when almost all costs are one. It cannot create a strict leading advantage there. For family 2 put q=M/2^b and a≤q. If q→∞ and q=o(d), use y=min(1/q,1/√d) in exp(t)Z(t) with y=exp(−t/2). We have h=d+O(log d), and the value divided by e d M is O(max(q²,d)/(dq))=o(1). For bounded q choose y=1/√d. The upper bound becomes (1+o(1))/q≤R/M+o(1).

For family 3 put q=M/2^b=o(d²), so h=d+O(log d), a=O(√q) and z=O(√q) by maximality of a. For q→∞ use y=min(1/√q,1/d^(1/3)) with y=exp(−t/3). The normalized upper bound is O(max(q^(3/2),d)/(dq))=o(1). For bounded q use y=d^(−1/3) to obtain at most R/M+o(1). Thus no strictly larger leading value can come from a degenerating v. When q is bounded, v→0 does not imply a vanishing normalized construction value. In particular the two higher families include the face at b=r.

### 6.5. Consequences of equality

We record what follows for any competitive sequence on the chosen subsequence. Let a denote the number of 1/k costs in the corresponding construction at b, with a=d for k=1. Write

    H₀=(t−T/2)/k,      s²=(1/4) sum_G w_i².

Equality in (10) implies s→0 and H₀=L+θ+o(1). Indeed by (6) and exponential moment bounds, convergence of W_G to a constant implies its variance tends to zero. The p_i(1−p_i) are bounded below on G, so sum_G w_i²→0, and the mean on G is T/2+o(1). The number of nonbackground coordinates with w_i in any fixed neighborhood of H₀ is (ρ+o(1))d, by the count form of convergence to the single atom at θ. There are o(d) such coordinates strictly below H₀−ε for each fixed ε>0, using tightness below bounded offsets and the O(1) exceptions. We do not require all remaining weights to be uniformly near H₀. Moreover

    h/d→1,    a/d→ρ,    M/2^b=O(d^(k−1)).

For k=2,3 we have the useful strict slack

    lim M/[2^b C(a,k−1)] = v/ρ^(k−1) ≤ 2 C_k ρ ≤ 2 C_k.                      (12)

For k=3 also ρ≥1/(2 C₃)>0.91. These claims follow from (11).

## 7. From asymptotic concentration to an exact inequality

The remaining issue is precision. An o(1) relative error could still hide a positive improvement. Suppose there were strict violations V(x)>max B(k,b) along a sequence with d→∞. Take the subsequence obtained in Sections 2–6. Here we use uniform counting on the background, not the tilted law. Write

    X=sum_G w_i (B_i−1/2),    B_i independent fair bits.

This X is symmetric with variance s² and fourth moment at most 3s⁴ by expansion. A subset of nonbackground weights of sum u passes for precisely the fraction Pr(X<kH₀−u) of the backgrounds.

### 7.1. Extracting a deterministic count

Sort the h nonbackground weights increasingly. Put A=ceil(0.99 a) and

    ℓ=max(0,w_(A)−H₀),    χ=Pr(X<−kℓ).

Here w_(A) is the A-th sorted weight. By Section 6.5, ℓ=o(1). Every k-subset of the first A weights passes on this tail. Hence χ C(A,k)≤M/2^b and χ=O(1/d). If s>0, Cauchy–Schwarz applied to X² on |X|>s/2 gives Pr(|X|>s/2)≥3/16. By symmetry χ could not tend to zero with kℓ≤s/2. In particular s≤2kℓ eventually, including when s=0.

Let J denote the number of subsets of the h weights with sum **strictly less** than kH₀−kℓ. Each passes for at least 1−χ of the backgrounds, by symmetry including a possible atom at kℓ. At least C(A,k)−J of the earlier k-subsets are extra and pass with probability at least χ. Thus

    M/2^b ≥ (1−χ)J + χ(C(A,k)−J).

We also have J≤(M/2^b)/(1−χ)=O(d^(k−1)), so C(A,k)>2J eventually. This gives the exact integer bound

    J ≤ Q=floor(M/2^b).                                                       (13)

This step is needed even for an extremely small background variance. Ignoring the probability of a rare large background deviation would not justify the floor in (13).

### 7.2. Excluding a cheap exceptional coordinate

For k=1, Q=1. The empty set in (13) leaves no room for any weight below H₀−ℓ. For k=2,3 no weight can be below H₀−(k−1)ℓ eventually. Otherwise the offending coordinate lies among the first A. Its union with any k−1 of the other first A weights has sum strictly less than kH₀ and passes for at least half the backgrounds. Each of the k−1 subsets alone passes with probability 1−o(1), uniformly, since the margin tends to infinity. This would give

    M/2^b ≥ (3/2−o(1)) C(A−1,k−1),

which contradicts (12), as (3/2)(0.99)^(k−1)>2 C_k for both k. For every k the number of weights below H₀ is o(d). Indeed all k-subsets of those weights pass for at least half the backgrounds. Their number is O(d^(k−1)), so the number of such coordinates is O(d^((k−1)/k)).

### 7.3. Removing the background without a loss

Let t* be the minimizing tilt for the proposed construction (k,b), and define

    β=t*/(kH₀),      y=exp(−βH₀)=(k+o(1))/a,      f(u)=log(1+exp(−βu)).

The asymptotic form of y follows from (1), or y=1/(d−1) for k=1. In particular β→1. Evaluate the actual vector at tilt βt. The logarithm of the resulting upper bound on V is

    b log 2 + kβH₀ + sum_{i outside G} f(w_i) + sum_G log cosh(βw_i/2).        (14)

The last sum is O(s²)=O(ℓ²) since log cosh z≤z²/2. For i outside G put u_i=max(H₀,w_i−ℓ), using u here for the modified weight. There is a constant c₃>0 along this subsequence such that eventually

    sum_{i outside G} f(w_i) + sum_G log cosh(βw_i/2)
        ≤ sum_{i outside G} f(u_i) − c₃ ℓ.                                    (15)

Indeed for ℓ>0 at least a−A−o(a) coordinates lie between H₀+ℓ and H₀+1, by the definition of the order statistic and Section 6.5. Decreasing each by ℓ increases f by at least a constant times ℓ/a since −f'(u)=β/(1+exp(βu)). The only adverse changes come from raising weights below H₀. There are o(d) of these and each rises by at most kℓ, costing in total o(ℓ). The background penalty is also o(ℓ) along ℓ>0. If ℓ=0 then s=0, there are no weights below H₀ by Section 7.2, and (15) holds with equality.

It remains to bound the modified sum by its value at the candidate weights H₀, 2H₀, ... plus an error at most ε_d ℓ with ε_d→0. In particular this representation of the error is zero at ℓ=0. The prefactor in (14) is exactly that for the candidate.

### 7.4. One and two

For k=1 the result follows immediately from u_i≥H₀. For k=2 at most a of the u_i are strictly below 2H₀−3ℓ. Indeed w_i≤u_i+ℓ and such singletons are counted along with the empty set in (13). The sum is thus bounded by

    a f(H₀)+(h−a) f(2H₀−3ℓ).

Replacing the last argument by 2H₀ changes this bound by O(h y² ℓ), as required.

### 7.5. Three and the half-integral vertices

Suppose k=3. Put K=3H₀−5ℓ. Truncate modified costs above K down to K, which cannot lower the sum of f. We have K>2H₀ eventually. The empty set, singletons and pairs with modified sum strictly below K number at most Q by (13). Indeed truncation does not create a strict pass, and the corresponding unmodified sums increase by at most 2ℓ, so are strictly below 3H₀−3ℓ. No triple passes.

In the box [H₀,K]^h impose a sum of at least K on every singleton or pair that failed this last strict test. This compact polytope is nonempty and permits at most Q passing subsets everywhere. The convex function sum f attains a maximum at a vertex, since any point is a convex combination of vertices. Each vertex coordinate is one of

    H₀,  K/2,  K−H₀,  K.

For completeness, join coordinates on tight pair inequalities. A connected component meeting a fixed bound H₀ or K is determined by alternation. A K coordinate has no tight neighbor. Otherwise an odd cycle forces K/2, and a bipartite component without a bound admits small opposite perturbations on its two sides in both directions. The latter contradicts extremality, including an isolated unfixed coordinate. This is the half-integrality argument for pair constraints, supplied here to cover the boundary and singleton conventions.

Let l,c,z' count the first three coordinate types. The exact passing count at a vertex is

    1+l+C(l,2)+(l+1)c+z' ≤ Q.

Only pairs of two costs H₀,H₀ or one H₀ and one K/2 pass. In particular l≤a. If l=a, either there is no space left or the spare budget is less than a+1. Thus c=0 and z'≤z. This gives an upper bound

    a f(H₀) + z f(K−H₀) + (h−a−z) f(K).

Replacing K by 3H₀ changes the bound by at most O(h y² ℓ).

If l<a put D'=a−l. Then c=O(D') uniformly. For l<a/2 use h=O(a). For l≥a/2 and a<h use Q<1+(a+1)+C(a+1,2), subtract 1+l+C(l,2) and divide by l+1. If a=h then c≤D' directly. In all cases the contribution of c coordinates is O(D' y^(3/2))=o(D' y). The other h−l−c coordinates beyond H₀ contribute at most (h−a+D')(1+o(1)) y². Dividing that bound by D' y gives at most

    3(1−ρ)/ρ + o(1) < 1

by Section 6.5. But removing D' of the H₀ coordinates costs D' f(H₀)=(1+o(1))D' y. Thus this vertex is strictly worse than even a f(H₀) alone for large d.

Combining (14) and (15) with these deterministic bounds gives log V≤log B(k,b) eventually. When ℓ>0 the negative term in (15) absorbs the vanishing error coefficient, and when ℓ=0 no absorption is needed. This contradicts strict violation and proves Theorem 1.

## 8. Scope and standard ingredients

The proof gives eventual uniformity by contradiction. It gives no explicit finite d₀, and comparing a finite list of examples alone does not show that their largest value is optimal in small dimensions. The assumption of independent binary coordinates is essential to the formulation. The connection to a one-sided exponential estimate here concerns the extremal value of the bound, not a universal pointwise bound on the ratio at a threshold of given standardized distance.

* Section 3 uses the classical independent-summand Berry–Esseen estimate, as stated for example in [S. G. Bobkov, equation (1.2)](https://doi.org/10.1007/s00041-023-10054-y). No best constant is needed.
* Section 4 uses standard weak convergence, characteristic functions and the Lindeberg central limit theorem. A general reference is [Durrett, Probability, fifth edition](https://doi.org/10.1017/9781108591034).
* Section 7.5 uses a standard half-integral vertex argument, related to [Nemhauser and Trotter, Mathematical Programming 8 (1975)](https://doi.org/10.1007/BF01580444). The strict count and weighted objective comparisons are separate steps here.

The research manuscript gives further prior-art comparisons and provenance. The ancillary enumerations are evidence about the stated grids, independent of the asymptotic proof.
