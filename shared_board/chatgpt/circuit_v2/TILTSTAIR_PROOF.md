# TILTSTAIR | The binary staircase and its first competing shapes

Research proof for [the proposed comparisons](TILTSTAIR.md). The finite argument uses a projection inequality from [TILTMASS](TILTMASS_PROOF.md). The proof at linear counts uses the same elementary inequality. Neither argument assumes sharpness of the continuous interpolation in [TILTSCALE](TILTSCALE_PROOF.md). Counts are of words, not of levels. Logs without subscripts are natural.

## 1. A cap at the mean

For a law of n independent bits let H be its entropy in nats. Let U(n,M) be the supremum of exp H under a cap M on the number of positive-probability words with probability at least exp(−H). Include ties. Set

    r = floor(log₂ M),    R = 2^r,   d = n−r,   A = d−1.

Work with n≥r+5. For b=0,...,r define

    a = a(b,M) = min(n−b, floor(M/2^b)−1)
    B(b) = 2^b min_{0<y≤1} (1+y)^a (1+y²)^(n−b−a) / y²
    F = B(r) = R d^d / (d−1)^(d−1).

**Theorem.**

* If A≥8M then U(n,M)=F.
* For each fixed L>0 there is an n₀(L) such that for n≥n₀(L) and 1≤M≤Ln, U(n,M)=max B(b).
* If M≤n+1, eventually only b=0 and b=r are needed. For M→∞ and n/M bounded above and away from zero,

      U(n,M)/(e n M)
        = max{ R/M, (e/4) max_{b≥0 integer} min(2^b n/M, M/(2^b n)) } + o(1).

  The least asymptotic sufficient length coefficient, uniformly over caps, is e/2 in the sense specified in Section 9.

The exact statements also hold for the following auxiliary problem. Give the coordinates arbitrary nonnegative costs x_i. For subsets J of coordinates use c(J)=sum_{i in J} x_i. Subject to at most M subsets of cost **strictly below** 1, maximize

    V(x) = inf_{t≥0} e^t Z(t),       Z(t)=∏(1+exp(−t x_i)).

In particular, an optimized exponential upper bound, multiplied by 2^n for the uniform reference, can be a step function of the number of allowed points. Only the worst value over scores is specified.

## 2. Reduction and examples approaching the bound

At each site of a product source select a most probable bit and label it zero. A one costs the log odds of zero versus one, with zero cost in a tie. For a forced bit replace infinite cost by any finite number above the expected total cost. This does not change the expectation or add qualifying words. On the support the difference between self-information and entropy is cost minus expected cost. Choose a cutoff strictly above the mean but below every larger cost and divide the costs by this cutoff. There is a larger cost since the full cube would violate the cap. The set c<1 now has exactly the desired size. Under the product law the normalized expected cost is strictly below 1.

For any t≥0 relative entropy from the normalized law proportional to exp(−t c) gives H≤log Z(t)+t E c. Thus exp H≤V(x), strictly so if t minimizing the latter is positive. Replacing x_i>1 by 1 only increases the upper estimate while preserving the strict event.

Conversely take b zero costs, a costs of 1/2 and n−b−a costs of 1. The strictly qualifying set has 2^b(1+a)≤M elements. Its V is B(b) by setting y=exp(−t/2). The minimizing y is the unique root in (0,1) of

    a y/(1+y) + 2(n−b−a)y²/(1+y²) = 2.

Indeed the left side increases strictly from zero to at least (n−b)/2>2. Take the product law proportional to y^(2c) with y slightly **smaller** than the root. Its expected cost is slightly below 1 and above 1/2. It therefore has exactly the intended qualifying words and exp H tends to B(b). At the root itself ties of cost one are included, so substituting that law would in general be incorrect.

For fixed b the minimum defining B(b) increases with a, since (1+y)/(1+y²)>1 at an interior minimizer. If a smaller actual cap m≤M proves convenient, B(b) at cap m is therefore bounded by the corresponding candidate at M. The face values also increase with r for d≥5. The derivative of log[d^d/(d−1)^(d−1)] is log(d/(d−1))<log 2 here.

In Sections 3–7 **m** denotes the actual number of subsets with c<1. Use r,R,d,A and a with m replacing M there. A cap can be recovered by the preceding monotonicity. Order the clipped costs increasingly. Write k for the number strictly less than one. The empty set and the k singletons qualify and no other coordinate can occur, so r≤k≤m−1.

## 3. Controlling the cost at the face tilt

Let t₀=log A, s=√A. For 0≤l≤n put

    P_l(t)=sum_{J in first l, c(J)<1} exp(−t c(J)),    P=P_n(t₀).

Two regimes suffice. We first show that if P>5R/6 then V≤F, whenever A≥8m. The same implication holds along every sequence m→∞ with n/m bounded above and away from zero, for all sufficiently large indices. In the latter case limits below are taken on such a sequence.

Let h be the number of x_i<1/2. Consider the law on the m qualifying subsets proportional to exp(−t₀ c). Put D=m/P. If i≤h has inclusion probability p_i and z_i=exp(−t₀ x_i), insertion of i into an absent subset of cost below 1−x_i gives

    p_i ≥ z_i (1−p_i−Pr{c≥1/2}).

The expectation of exp(t₀ c) is D. Markov's inequality applied to exp(t₀ c)−1 bounds the last probability by (D−1)/(s−1). Expanding the product for exp(t₀ c) and keeping only the constant and linear terms gives

    D−1 ≥ [1−(D−1)/(s−1)] sum_{i≤h} tanh(t₀ x_i/2).

If h≥r+1, the first r+1 costs sum to at least one since otherwise there would be at least 2R qualifying subsets. Concavity on [0,1/2] then bounds the sum of hyperbolic tangents below by 2 tanh(t₀/4)=2(s−1)/(s+1). Solving the inequality gives

    P/R ≤ (m/R) (s+3)/(3s+1).

If the square bracket was negative the bound follows already from D>s. At proportional lengths the right side is at most 2/3+o(1). In the finite regime h≥r+1 is possible only for m≥7, since all pairs among the h sites qualify. For 7≤m≤13 use m/R≤7/4 and s≥7. For m≥14 use m/R<2 and s≥√112>31/3. Both bounds are less than 5/6.

If h<r then P/R≤1/2+m/(R s) by separating subsets limited to the first h from the others. In the finite regime with r≥1 the second term is less than 1/(2√R)≤1/(2√2), and the sharper value for r=1 is at most √3/(2√8)<1/3. For r≥2 the first bound suffices. The second term tends to zero at proportional lengths. This eliminates h<r.

It remains that h=r. Write S for the sum of the first r costs and u=t₀ S. Since

    (1+exp(−v))(1+exp(−w)) ≤ 2(1+exp(−v−w))   for v,w≥0,

the contribution limited to the first r, divided by R, is at most (1+exp(−u))/2. For r≥2, if S≥1 then P/R≤(1+1/A)/2 + m/(R s)≤33/64+1/4 in the finite regime, and at most 1/2+o(1) at proportional lengths. For r<2, S<1 is immediate.

Thus all R subsets of the first r qualify. At most m−R further terms contribute, each at most 1/s. In the finite regime (m/R−1)/s≤1/6 by s≥√40 for m≥5 and direct substitution for the smaller values. At proportional lengths this term tends to zero. We conclude exp(u)<3. The loss in log product on the first r coordinates relative to r completely free bits is at least

    log[2 exp(u)/(1+exp(u))] ≥ (exp(u)−1)/(2 exp(u)) ≥ (exp(u)−1)/6.

The first inequality uses log z≥1−1/z. Every remaining cost is at least 1−S, since all the first r together with a cheaper singleton would give 2R qualifying subsets. On each of the k−r other active coordinates the possible log gain relative to cost one is at most (exp(u)−1)/A. This proves V≤e^t₀ Z(t₀)≤F in the finite regime.

At proportional lengths we can exploit the bound on the total number of additional words. For i>r set δ_i=1−x_i. Let j_i be the number of subsets of the first r with cost below δ_i. Then sum j_i≤m−R and

    r δ_i ≤ j_i S.

Indeed for δ_i>0, charge S for every singleton of cost below δ_i and at most S in total for the remaining singletons, using also the empty set. If S>0, convexity gives exp(t₀δ_i)−1≤(δ_i/S)(exp(u)−1). The summed gain is therefore at most

    [(m−R)/(r A)](exp(u)−1) = o(1)(exp(u)−1).

For S=0 all other costs must equal one. This proves the claimed implication in both regimes with strict loss if S>0.

## 4. Light passing mass and a change of tilt

Suppose henceforth P≤5R/6. We give the product estimate used twice below. For any initial segment of length l, let Z_l(t) be its full exponential sum. Under the corresponding product law normalized by Z_l, write p for the probability of cost less than one. Project this event by forgetting one coordinate, then lift the projection back to the whole product. Denote these l probabilities by q_j.

A newly admitted point has weight at most exp(−t), and there is at most one such new point per original qualifying point because the alphabet is binary. Thus

    q_j/p ≤ 1 + m exp(−t)/P_l(t).

The product projection inequality gives ∏q_j≥p^(l−1). For completeness, take the law conditioned on the event. Its relative entropy from the product is log(1/p). For each coordinate deletion, relative entropy on the projection is at least log(1/q_j) by conditioning the reference law on the projected support. The sum of projected entropies is at least (l−1) times the unprojected entropy by the chain rule and monotonicity under conditioning. Each reference contribution appears l−1 times. Hence the sum of projected relative entropies is at most (l−1) log(1/p), as required. This is the familiar entropy proof of the weighted projection estimate. See [the earlier account](TILTMASS_PROOF.md) for references.

It follows that

    Z_l(t) / P_l(t) ≤ [1+m exp(−t)/P_l(t)]^l.

For l=0 this also holds with both sums one. Choose τ(l) by

    exp(τ(l)) P_l(τ(l)) = A R,        t₀ ≤ τ(l) ≤ log(A R).

Existence and uniqueness follow because the left side is strictly increasing to infinity, with the empty set contributing exp(t). At log A it is at most 5AR/6. In particular exp(−τ(l))≤5/(6A). With this choice we get

    V(x) ≤ A R [1+m/(A R)]^l ∏_{i>l} [1+exp(−τ(l) x_i)].                 (1)

In the finite regime use l=k. The last product is at most (1+5/(6A))^(n−k). The tangent to log at 1+1/A bounds the log of (1) minus log F above by

    r log(1+1/A) + [k(m/R−1)−(n−k)/6]/(A+1).

Since (A+1) log(1+1/A)≤1+1/A, a sufficient condition for strict loss is

    k(m/R−1) + r + r/A < (n−k)/6.

With k≤m−1 and n≥8m+r+1 the available slack before r/A is bounded below by (m+8−5r)/6. One has 5r≤m+8 at every m≥1, by checking r through 4 and then using the geometric growth of 2^r. Moreover the slack estimate discarded k(2−m/R)≥k/R≥r/R, which more than pays r/A if r>0. For r=0 there is positive slack already. This completes the finite part by (1).

## 5. Proportional lengths and the scale of small costs

Suppose the eventual assertion fails for arbitrarily large n and caps M≤Ln. Take a sequence violating it. By Section 2 we may use the actual count m. The finite estimate reduces us to m→∞ with n/m bounded above and away from zero. By Section 3 we may assume P≤5R/6. Along this sequence F/(AR)→e. If l=o(m), the middle factor in (1) tends to one, so the remaining product must have log at least 1−o(1).

Write w=log m. Take subsequences below whenever needed. Counts below each of a countable list of thresholds may be assumed either bounded or tending to infinity, by successive extraction and a diagonal subsequence. Positive rational constants suffice. For 0<u<1 let N(u) count costs strictly below u. For j=floor(1/u) every collection of j such coordinates qualifies. Therefore

    N(u) ≤ j m^(1/j) ≤ u^(−1) exp(w u/(1−u)).                              (2)

If there are fewer than j this is immediate. Otherwise use C(N,j)≥(N/j)^j. In particular N(C/w)=O_C(w) for every fixed C>0. Another useful observation is that if N(u)→∞ with u≤1/2 then N(1−u)=o(m). Each distinct pair with one cost below u and the other below 1−u qualifies. The elementary bound N(u)(N(1−u)−1)≤2m suffices.

**Case 1.** N(c/w)→∞ for every c>0. Take c=1/40 and l=N(1−c/w)=o(m). Equation (1) and τ(l)≤2w+O(1) bound the log of the remaining product above by

    n (5/(6A)) exp(2c+o(1)) → (5/6) exp(2c) < 1.

**Case 2.** N(c/w) is bounded for some c>0, but N(C/w)→∞ for some fixed C. Now P=o(m). Indeed for any fixed J>0, a subset with cost below J/w uses only O_J(w) available coordinates by (2). Except for boundedly many coordinates, it can use at most J/c of them. Thus only polynomially many such subsets in w occur. The others together contribute at most m exp(−J(1+o(1))). Take J arbitrarily large. Use l=N(1−C/w)=o(m). Then exp(−τ(l))=P_l(τ(l))/(AR)≤P/(AR)=o(1/m), so the log of the tail product tends to zero.

**Case 3.** N(C/w) is bounded for every fixed C, while N(u)→∞ for every fixed u>0. Take l=N(3/4)=o(m). At t=7w/4 we claim

    sum_{x_i<1/2} exp(−t x_i) = o(w).

The range [1/3,1/2) costs O(√m exp(−t/3))=o(1) by counting pairs. Up to 1/3 use the identity integrating t exp(−tu) times the count below u, with the endpoint contribution exp(−t/3)N(1/3). The part up to C/w is bounded for fixed C. For C/w≤u≤1/3 use N(u)≤u^(−1) exp(3wu/2) from (2). After division by w this part is bounded by (7/4) times the integral from C to infinity of exp(−v/4)/v. It tends to zero as C grows.

Any passing subset contains at most one cost ≥1/2. Hence P_l(t)≤exp(o(w))(1+n exp(−t/2)), and exp(t) P_l(t)≤m^(15/8+o(1))=o(AR). Thus τ(l)>t. The log of the tail product is at most n exp(−3t/4)=o(1). This excludes the third case.

## 6. Boundedly many vanishing costs

In the remaining case N(u) is bounded for some fixed u>0. Pass to a further subsequence so that exactly b costs tend to zero and all other costs stay above some fixed η>0. This is possible by ordering and taking limits of the bounded initial list. Write S for the sum of the first b costs, so S=o(1). The index b is fixed throughout this case.

Here a=a(b,m) has order m. At the minimizing y of B(b) the root equation of Section 2 gives

    y = 2/a + O(1/m²),    t = −2 log y = 2 log m + O(1),
    B(b) = (1+o(1)) (e²/4) 2^b a².                                         (3)

Indeed y≤2/(a−2) for a>2, so the quadratic term in the root equation is O(1/m). Use a log(1+y)=2+o(1). Write f(x)=log(1+exp(−tx)). By (2) and the pair estimate in Case 3,

    sum_{η≤x_i<1/2} f(x_i) = o(1).

On [η,1/3) the integral now begins at η, giving exponential decay in w. The contribution from [3/4,1] is O(n exp(−3t/4))=o(1). Let J consist of indices beyond b with cost below 3/4. Write j=|J|. Every such singleton combined with any subset of the first b qualifies, so j≤a. Compare log Z(t) with

    b log 2 + a f(1/2) + (n−b−a) f(1).

For a violation of the proposed theorem log Z(t) must be greater than this value. The total possible gain from entries below 1/2 in J or from the last group is o(1). Since f(1/2) is asymptotic to 2/a we obtain j/a→1. Also the log loss from the first b must tend to zero. The product bound of Section 3 implies t S→0.

There is one more restriction on a violating sequence,

    m/(2^b j) ≤ √2 + o(1).                                                     (4)

If a is limited by floor(m/2^b)−1, the ratio tends to one. Otherwise a=n−b. At the tilt in (3) the preceding estimates give V≤(1+o(1))B(b). If m/(2^b a) were larger than √2 by a fixed amount along a subsequence, the feasible candidate with b+1 free bits would have by (3) a value at least (1+γ)B(b) for some fixed γ>0. Indeed its asymptotic ratio is twice the square of min(1,m/(2^(b+1) a)), up to o(1). This contradicts violation of **every** candidate. This proves (4).

## 7. From the limiting comparison to an exact one

A vanishing error in Section 6 is insufficient for an exact maximum. We compare gains and losses at the same t as in (3).

First allocate the a slots of cost 1/2 to all j entries in J and any further coordinates beyond b having cost below 1−S. They fit, since each such singleton can combine with all 2^b subsets. Complete to a slots arbitrarily. Outside J a coordinate assigned cost 1/2 cannot yield a gain. The remaining n−b−a coordinates have cost ≥1−S. Their total possible gain is at most

    n exp(−t) (exp(t S)−1) = o(1) t S.

If S>0 the loss from the b initial coordinates is at least t S/3 for all sufficiently large indices. For S=0 both these quantities are zero.

Now let δ be the largest positive shortfall below 1/2 in J, or zero if none. If δ>S, choose a coordinate with cost 1/2−δ. Any other coordinate of J of cost below 1/2+δ−S makes a pair of cost less than 1−S with it. Those pairs also combine with every initial subset, consuming 2^b qualifying words each in addition to the empty and singleton choices on J. By (4) at most (√2−1+o(1))j other coordinates can be this cheap. At least j/2 have cost at least 1/2+δ−S for all sufficiently large indices. Their total loss is at least

    (j/2) [ y/(1+y) ] (1−exp(−t(δ−S))).

This follows from −log(1−z)≥z. The prefactor tends to one. The total possible gain at costs below 1/2 in J is o(1), so t max(δ−S,0)→0. Hence tδ→0. By counting pairs there are at most √(2m)+1 costs below 1/2. Their positive gains in J are bounded in sum by

    (√(2m)+1) y (exp(tδ)−1) = o(1) tδ.

The two losses just proved dominate both gains, since δ≤S+max(δ−S,0). If S and δ both vanish, the slot assignment gives the desired inequality directly. In all cases e^t Z(t)≤B(b) eventually, a contradiction. This closes the last case. Taking a violating sequence was sufficient to prove a single n₀(L) works across the entire stated range. It did not supply a numerical value of n₀(L).

## 8. Which of the candidates matters?

Return to the original cap M. If M/n tends to zero the finite regime applies eventually. In the proportional range M/n bounded above and away from zero, any bounded b has (3) uniformly over a fixed finite set of b. The candidate b=r has F=(1+o(1)) e n R. Other indices tending to infinity cannot improve the maximum. Here are the details.

Take any sequence b→∞ with b<r. Write a=a(b,M), h=n−b. If a→∞, evaluate B(b) at y=1/(a+√h). The logarithm of the numerator after removing 2^b is at most two, and

    B(b) = O(2^b(a²+n)) = o(M n)

because a≤M/2^b, 2^b/M→0 and M/n is bounded. If a stays bounded, evaluate at y=1/√(h−1). The resulting upper estimate is (1+o(1)) e n 2^b and 2^b≤R/2. A subsequence suffices to cover oscillating choices. Therefore bounded b and b=r give the asserted leading formula, using (3). Formally, the displayed maximum over all nonnegative integers in Section 1 is reached at bounded b when M/n is bounded. It compares adjacent powers of two to M/n.

If M≤n+1 the leading candidate for bounded b is b=0 and each other fixed b loses a factor at least two asymptotically compared with b=0. The preceding argument for b tending to infinity and the finite flat theorem therefore give the exact two-candidate conclusion for all sufficiently large n, uniformly in this range.

## 9. A sharp uniform length coefficient

Let ε>0. For all sufficiently large M and all lengths n≥(e/2+ε)M the ceiling equals F exactly. Otherwise take a violating sequence. The finite result bounds n/M above. The only competitor then has b=0. By (3),

    B(0)/F = (1+o(1)) (e/4) (M/R) (M/n).

This is bounded strictly below one. Conversely take M=2^(q+1)−1 as q grows. Choose any constant c strictly between max(1,e/2−ε) and e/2 and take n=ceil(c M). Then B(0)/F→e/(2c)>1. The length exceeds (e/2−ε)M. The coefficient is an infimum, and Section 10 examines the endpoint.

A smaller pointwise threshold can apply to other cap sequences. For M=3×2^q the leading switch is at n/M=3e/8. In particular at n=M the asymptotic ratio of B(0) to F exceeds one, but by less than two percent. At n=2M the face wins eventually.

These exact and limiting comparisons are proved for products. Without independence, even a cap of one allows exp H arbitrarily close to 2^n by giving one word slightly more mass than the rest. The verification tables test only finite examples. The proof of the eventual result uses passage to subsequences throughout.

## 10. Location of the last switch, including the logarithmic term

This refinement follows from the formulas. It was not in the list of finite predictions. It explains why the two adjacent lengths in the crossing check are enough once the first switch has been located.

Fix M≥24 and allow **real** n≥M−1 in the two functions F and B(0). Their ratio B(0)/F is strictly decreasing. In fact the log derivatives of B(0) and F are log(1+y²) and log(1+1/A), respectively. Differentiation of the former gives no contribution from the changing y because it minimizes the function at an interior point with strictly increasing stationarity equation. Substitute 1/√A into that equation. Its left side exceeds two if

    (M−1)(A+1) > 2(1+√A)(M−1−r).

This holds for A≥6. The minimizing y is strictly smaller than 1/√A. In particular the crossing is unique if it exists. For fixed M and n large, evaluation at y=1/√A gives a limiting upper ratio of 1/R, strictly below one.

For c=e M/(4R) and any bounded real z, put n=c M+r+z and suppose n≥M−1. Uniformly over this range,

    M log(B(0)/F) = 4c−8 − (z−1/2)/c + O(log M / M).                           (4)

Indeed for n/M in a compact subinterval of (0,∞) in this domain, y=2/M+O(1/M²). Replacing y by 2/M changes log B(0) by O(1/M²), since its y derivative vanishes and the second derivative is O(M²) throughout that interval of y. Expanding the logarithms gives

    log B(0) = 2 log(M/2) + 2 + (4n/M−8)/M + O(1/M²),
    log F = log R + log d + 1 − 1/(2d) + O(1/d²).

Their difference yields (4). When c exceeds one by a fixed positive amount or more, the real crossing is therefore

    n* = c M + r + 1/2 + 4c²−8c + O(log M / M).

For these caps n* is inside the domain, by considering both signs in (4) and using monotonicity. An integer switch uses the ceiling of the **exact** crossing, not of a truncated expansion. Uniformity of the expansions also bounds the distance to the displayed prediction by O(log M / M) by bracketing the root.

For a uniform length statement take

    C* = 1/2 + e² − 9e/2.

For every fixed ε>0, all sufficiently large caps have U=F at every integer length at least (e/2) M + r + C* + ε. Conversely, on the sequence M=2R−1, every integer length from M−1 through (e/2) M + r + C* − ε has U>F for all sufficiently large R. Indeed the approximation for n* − ((e/2)M + r) is

    −(e/4)(M/R)(2R−M) + 1/2 + 4c²−8c + o(1).

For c near e/2 its limsup is attained along 2R−M=1, giving C*. More precisely any subsequence on which 2R−M diverges in this range has the displayed difference tending to minus infinity. For fixed positive integer difference, one gives the largest limit. Along sequences bounded away from e/2 on the low side, direct leading comparison already favors F by length (e/2)M + r + O(1). This argument uses the eventual two-candidate result, with monotonicity over the remaining lengths. Thus **the coefficient e/2 without a length correction does not suffice**. The excess length is logarithmic and is large compared with rounding along the last cap before each next power.
