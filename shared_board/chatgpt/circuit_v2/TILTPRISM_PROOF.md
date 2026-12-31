# TILTPRISM | The exact eventual optimum for alphabets of fixed size at least three

[Question and planned tests](TILTPRISM.md). This proof uses the [binary analysis](TILTTHREE_PROOF.md). Details of the changes for several letters per site are given here. In particular we cannot assume that the contributions of different letters at the same site are independent or that a background sum has a symmetric distribution.

## 1. Problem and result

Fix an integer q≥3. Among all products of n categorical laws on q letters, with otherwise arbitrary site probabilities, let U be the supremum of exp H, where the entropy H is in nats, under the constraint that at most M words have probability at least exp(−H). Write

    r=floor(log_q M),     d=n−r.

Let x_ij be nonnegative costs, with at least one zero at each site i. Let F be the words with total cost strictly below one. For |F|≤M also consider the supremum V* of

    V = inf_{t≥0} exp(t) ∏_i sum_j exp(−t x_ij).

For integers b_i in [1,q], put B=∏ b_i. The box construction has b_i zero costs at site i and all its other costs equal to one. Its value is

    A(b) = inf_{0<y≤1} y^−1 ∏_i [b_i+(q−b_i)y].

**Theorem.** For each fixed q≥3, for all sufficiently large d, uniformly in n and M,

    U = V* = max_{B≤M} A(b).

Let P_q(M) be the largest product of numbers in {1,...,q} at most M, with no limit on the number of factors. Uniformly as d grows,

    U = (1+o(1)) e(q−1) d P_q(M).

If M also tends to infinity then P_q(M)/M→1. For the exact answer one must optimize the displayed expression, not just maximize B.

As in Section 1 of the binary proof, take costs given by log probability ratios to a modal letter, with zero probabilities represented by large finite costs. Use a cutoff just above the expected cost and rescale to one. The relative entropy comparison gives U≤V*. For the boxes at least d sites have b_i<q, since at most r sites have b_i=q. The mean cost at zero tilt is at least d/q. For d>q the positive tilt giving mean cost one exists. Increase it infinitesimally to get actual laws with B qualifying words and exp H approaching A(b). This proves the lower comparison including the convention on ties.

## 2. Large nearly full boxes

Write a_i=(q−b_i)/b_i and S=sum_i a_i. When S→∞ the minimizing y solves sum a_i y/(1+a_i y)=1. Since 0≤a_i≤q−1 this gives

    1/S ≤ y ≤ 1/(S−q+1),    A(b)=(1+o(1)) e S B.                             (1)

The last assertion follows by expanding log(1+a_i y), with total quadratic error O_q(1/S). Using only b_i=q or 1 already gives S=(q−1)d and B=q^r>M/q. For fixed M a maximal product P_q(M) uses only finitely many factors larger than one and can be padded with ones, giving S=(q−1)d+O_M(1).

For M→∞, choose b_i from {1,q−1,q}. The number α=log_q(q−1) is irrational by coprimality. The largest circular gap among the fractional parts of jα, 0≤j≤J, tends to zero as J→∞. Indeed the pigeonhole principle gives a positive multiple with distance to the nearest integer positive and arbitrarily small, and successive multiples of this step produce a finite mesh in one of the two directions. Take J=floor(min(√r,√d)). For some j≤J the fractional part of log_q M−jα tends to zero. Use j factors q−1 and floor(log_q M−jα) factors q. The numbers of factors fit since j≤d eventually. With all remaining b_i=1, B=(1+o(1))M from below and S=(1+o(1))(q−1)d. In particular P_q(M)/M→1. This is the step unavailable when q=2.

## 3. Categorical version of the gap argument

Consider competitors with V at least (1−o(1)) times the best box, along any sequence d→∞. All constants below may depend on q. Pass to subsequences as needed. Choose t so F has tilted probability exactly one half. Put

    w_ij=t x_ij,    Z_i=sum_j exp(−w_ij),    p_ij=exp(−w_ij)/Z_i,
    Y=sum_i Y_i,    Pr(choose j at i)=p_ij,    Y_i=w_ij on that choice,
    L=log d,        Π=exp(t) ∏ Z_i,           m=|F|.

The sites are independent. As before m/Π=E[exp(Y−t) 1_F]=O(1/d). For each specified letter at each site, the event that the word fails but changing that letter to a fixed zero letter makes it pass has probability at most m/Π. Indeed this is an injection into F for that specified letter from the words selecting it, and each failing word has mass at most 1/Π. The same bound holds if a specified cheaper letter is used.

### 3.1. Scale of the variance

The entropy deficit D=n log q−H_t of the tilted law satisfies

    Var(Y) ≤ 2q D,     D ≤ d log q + |t−E Y| + O(1).

For the first inequality integrate the derivative s Var_s(Y_i) of the site deficit from 0 to 1, using probabilities proportional to exp(−s w_ij). Each letter probability in the integrand is at least its final probability divided by q, since the numerators can only be larger and the denominator is at most q. Minimize the expected square about a constant to get Var_s(Y_i)≥Var_1(Y_i)/q. The second inequality follows from Π≥c M d. Since |t−E Y|≤√(2 Var(Y)), Var(Y)=O(d). A site with some w_ij≥1 has deficit bounded below by a constant depending only on q, by compactness of the simplex and the ratio to a modal probability. Thus O(d) sites have any such letter.

Sections 3.1 and 3.2 of the binary proof give Var(Y)=O(L²) with the following details. The small independent summands for the Berry–Esseen argument are now the **whole** sites with every w_ij<1. Their centered absolute values are at most one, so the same conditional proof gives their standard deviation o(√Var(Y)) if the latter diverges. For each other site write −Cov(Y_i,1_F) as the sum over w_ij>w_il of

    (w_ij−w_il) p_ij p_il Pr(the rest passes with l and fails with j).

This identity follows by subtracting the product of the means, or by taking a second independent choice at i. Each term is at most w_ij min(m/Π,exp(−w_ij)), hence O(L/d). There are O_q(d) terms. The remaining absolute moment argument is unchanged. To truncate above 2L, replace the realized costs above 2L by zero before centering the variables. The discarded centered part has variance O_q(L²/d), and the centered retained site terms are bounded by 2L. They are independent across sites. The fourth moment bound used there does not require independence between the discarded and retained parts of the same site.

### 3.2. Poisson limit despite exclusive alternatives

Again (Y−t)/L is tight and every limit has an empty interval (−1,0), with half the mass on each side of that gap. The sum of probabilities over w_ij≥εL is O_{q,ε}(1) for every fixed ε>0. Indeed the variance at a site is at least (1/q) sum_j p_ij w_ij² by retaining all pairs with a fixed zero letter in the pair formula for variance. The maximum site probability of selecting such an expensive letter is o(1).

To repeat the compound Poisson argument for any chosen range of these letters, first select a letter in that range or leave the site unmarked according to its original probabilities. Independently at every site draw the cost conditional on being outside the range. Add all these independent conditional costs and the marked costs. To obtain the actual total one must subtract the conditional costs on the marked sites. This subtraction is O_P(1), since the expected number of marks is bounded and each conditional mean is bounded by q/e using the zero letter. At scale L the change vanishes. The product of characteristic functions for the marked costs has logarithm equal, up to o(1), to

    sum_{i,j in the range} p_ij (exp(i s w_ij/L)−1),

because the squared probabilities of marking a site sum to o(1). Thus any nonzero limiting jump measure on [ε,1−ε] produces exactly the forbidden independent convolution of Section 4.1 of the binary proof. The total probability in that range tends to zero. Above (1+ε)L the total probability and scaled second moments vanish by the O_q(d) count.

Call costs at least L/2 large. Let N count sites selecting such costs. Along a subsequence N converges to a Poisson variable of mean λ, and the sum of the large realized costs divided by L differs from N by o_P(1). Let Y₀ be the sum of independently drawn site costs conditional on avoiding the large letters at each site, independent of the markings. Its variance is O(L²) by the second moment estimate. At scale L, all terms of size above any fixed positive ε have vanishing total scaled second moment, using the just-proved absence of intermediate jumps and bounded conditional denominators. If the variance divided by L² had a positive limit, the Lindeberg theorem would give a normal convolution, again impossible. The translation is bounded by tightness of the total and of the other scaled terms, including the centered Y₀. Hence as in Section 4.2, λ>0, (t−E Y₀)/L→k for a positive integer k, and

    Pr(F differs from {N<k})→0.                                               (2)

## 4. Bounded offsets and the background

Let ν_d place mass p_ij at each large-letter offset w_ij−L. The upper tail mass above J is O_q(exp(−J)). For the lower tail below −J each letter has probability at least exp(J)/(qd), so there are O_q(d exp(−J)) such letters. Uniformly for each such letter, the probability of selecting it with N=k is at least a constant times p_ij, by omitting its site. Summing the exceptions to being pivotal across the tail gives at most

    k Pr(F,N=k) + sum_{tail} exp(−w_ij) Pr(F complement,N=k−1).

In fact a failing word that still fails after replacing the specified letter by the zero letter has mass exactly exp(−w_ij) times that of its image. The sum of these coefficients is bounded by q times the total large-letter probability. The exceptions are negligible by (2). Each remaining probability is at most m/Π, proving tightness of ν_d. The weak limit ν has total mass λ. Conditional on N=j fixed, the selected offsets in random order converge to j independent samples from ν/λ. Here the correct unnormalized masses for sampling are p_ij divided by the probability that its site avoids large letters. Condition the draws to use distinct sites. That conditioning has vanishing cost by the uniform smallness of the marking probabilities.

### 4.1. Tightness and reduction to bounded letters

The random variable W_d=Y₀−(t−kL) is tight. Indeed on N=k the actual excess equals W_d plus the selected offsets minus the sum of the removed conditional costs on marked sites. It is nonnegative with probability tending to one, which controls the lower tail. On N=k−1 the actual excess is the same expression minus L. Its exponential multiplied by d has bounded conditional expectation on F, by m/Π, and Pr(F complement | N=k−1)→0. The removed costs are tight even after this conditioning on N, since the conditioning event has positive limiting probability. This gives the upper tail. The variable W_d is independent of the large-letter selections by construction. At N=k we may drop the nonnegative removed costs from the subtracted term to obtain, for any limit W of W_d,

    θ=inf supp ν > −∞,     W≥−kθ almost surely.                              (3)

This uses the same support argument as Section 5.2 of the binary proof.

As in Section 5.3 there, the squared characteristic function moduli of W_d stay bounded away from zero on a common neighborhood of zero. For a conditional site with letter probabilities p'_ij the squared modulus is

    1 − 2 sum_{j<l} p'_ij p'_il (1−cos(s(w_ij−w_il))).

Retain pairs with one fixed zero letter, which has conditional probability at least 1/q. Integrating the negative logarithms over a neighborhood of zero now gives

    sum_{w_ij<1} w_ij² = O_q(1),       sum_{1≤w_ij<L/2} p'_ij = O_q(1).

The event of avoiding every medium letter, meaning a cost in [1,L/2), has conditional probability bounded below uniformly for the entire product. To see this, each site avoids medium letters with probability at least 1/q and the sum of the complementary probabilities is bounded. The sum of site costs conditioned on using only letters of cost below one therefore has mean within O(1) of t−kL. Its variance is bounded, and the bound on the difference of means follows from tightness of W_d.

In fact there are O_q(1) medium letters. To check this, fix one. Require exactly this medium choice at its site and exactly k−1 large letters at other sites with offsets in a fixed bounded interval of positive limiting mass whose endpoints are continuity points. Require every remaining letter to have cost below one. Uniformly in the fixed medium letter, the probability is at least a constant times p_ij. The large-letter count and bounded offsets event has probability bounded below after omitting its site, and the product avoidance bound applies to the unmarked remainder. With conditional probability bounded below, the sum on that remainder is within a fixed constant of t−kL, since at most k bounded sites have been removed from the all-small product. We then have Y−t=−L+w_ij+O(1)<0. The contribution of this event to d times m/Π is bounded below by a constant, using p_ij exp(w_ij)≥1/q. These events for different specified letters are disjoint.

Pass to a subsequence so each of the finitely many medium costs stays bounded or diverges. At site i let G_i consist of the bounded medium letters and all letters of cost below one. Its size b_i is at least one. The leftover medium letters are called exceptions. For the product conditioned on G_i at each site write Y_G for the summed cost. Let τ_i be the **uniform** mean of the costs in G_i and T=sum τ_i. Then

    sum_{i,j in G_i} w_ij²=O(1),     t−kL−T=O(1),     W_G=Y_G−(t−kL) ⇒ W.       (4)

Indeed the exceptions disappear in probability. The difference of the tilted and uniform means summed over G_i is bounded by the sum of squared ranges, by integrating site variances over inverse temperatures from zero to one. The bounded variance and tightness give the claim. All fixed exponential moments of W_G converge, by the same centered log moment argument as in the binary proof, here using the squared site ranges.

### 4.2. How many alternatives matter?

Write g_i=sum_{G_i} exp(−w_ij). As in Section 5.4 of the binary proof, log Π=log M+O(L) using N=k−1. Since the summed large-letter probability is bounded and there are finitely many exceptions, sum log(Z_i/g_i)=O(1). Expanding the background products by integrating their means gives sum log g_i=log B−T+O(1). Therefore

    log B = log M+O(L),        sum_i log_q(q/b_i) = d+O(L).                    (5)

The number of sites with b_i<q is O_q(d). By convexity of q^x−1 on [0,1],

    S=sum_i (q−b_i)/b_i ≤ (q−1) sum_i log_q(q/b_i) ≤ (q−1)(d+O(L)).

For large letters p_ij exp(w_ij−L)=1/(d Z_i). Replacing Z_i by b_i in this last sum has total error o(1). On the O(d) sites involved, sum |b_i−g_i|=O_q(√d) by (4) and Cauchy–Schwarz, and sum (Z_i−g_i)=O_q(1) by the total rare mass bound. In particular

    0 < ρ=∫ exp(u)dν(u) ≤ liminf S/d ≤ q−1.                                    (6)

On bounded continuity intervals the sum of 1/(d b_i) over the large letters there tends to the corresponding integral.

## 5. From the gap to a feasible box

Selecting k−1 large letters on distinct sites, with bounded offsets, costs a factor 1/b_i for each specified letter in counting relative to B. For every such choice, a 1−o(1) fraction of the remaining uniform background passes since the expected slack is L+O(1) and the variance bounded. The count of ordered selections using a repeated site has total weight O_q(d^(k−2)) if k≥2, by the bounded number of letters per site. Hence

    liminf (k−1)! M/(B d^(k−1)) ≥ ρ^(k−1).                                     (7)

When k=1 we also have B≤M **exactly** eventually. This requires care because the uniform background need not be symmetric. Let p=lcm(1,...,q). At each site cyclically order G_i. For a failing background word form p words by simultaneous cyclic shifts by 0,1,...,p−1 at each site. They have mean total cost T. Since the original cost is at least t, a companion shift has cost at most T−(t−T)/(p−1). On each of order d distinct sites choose one large letter of cost L+O(1), which is possible by the positive limiting mass on some bounded offset interval. Replacing the companion's letter at any one such site gives a passing word, since its cost is at most

    T−(t−T)/(p−1) + L+O(1) < t

by (4). For a fixed site and shift, at most q originals yield the same result. Outputs from distinct sites are disjoint since each has just one letter outside G. Thus one can count at least as many additional words as failed background words for large d. This proves B≤m≤M, also if the failing fraction tends arbitrarily rapidly to zero.

### 5.1. Upper bound

We have

    Π/(B d^k) → exp(λ)/E exp(W).

Indeed E exp(W_G)=exp(−t+kL) B/∏ g_i. Also ∏(Z_i/g_i) tends to exp(λ) since the total exceptional probability vanishes and the maximum large-letter site probability tends to zero. Under a further change t'=t(1+s/L), fixed real s, the ratio of the new and old exponential sums tends to

    exp(s k + λ(exp(−s)−1)).

For the background this follows immediately from (4) and its exponential moment estimate. More explicitly, the prefactor times the ratio of background products equals exp(sk) E exp(−s W_G/L). For the remaining factors, each g_i at the new tilt has ratio 1+O_s(1/L) to its value at the old one, uniformly since the background costs are bounded. The summed ratios of large-letter contributions to those background products tend to λ exp(−s), by concentration at w_ij/L=1 and the bound O_{q,s}(d exp(−2L(1−|s|/L))) above 2L. Their individual site maxima vanish, so taking logs introduces o(1) total error. The finitely many exceptions contribute o(1) at either tilt.

Taking s=log(λ/k) as before gives

    limsup V/(B d^k) ≤ (e λ/k)^k / E exp(W)
                     ≤ (e λ exp(θ)/k)^k ≤ (e ρ/k)^k.                          (8)

Together with (7) this bounds the upper limit of V/[e(q−1)d M] by C_k ρ/(q−1), where C_k=(k−1)! e^(k−1)/k^k. Recall C₁=1 and C_k decreases strictly with k.

### 5.2. Equality forced by the box lower bound

For M tending to infinity the lower comparison in Section 2 forces k=1, ρ=q−1, B/M→1 and equality throughout (8). For fixed M, (7) first forces k=1. Since then B≤M, B≤P_q(M). Section 2 and (8) force B=P_q(M) eventually, ρ=q−1 and equality in (8) in this case also. These two cases cover arbitrary sequences by extracting subsequences. This proves the leading formula. In both cases S/d→q−1.

Equality implies W is constant. By (4) and the exponential moment bounds, the tilted background variance tends to zero. All its letter probabilities on G_i are bounded below uniformly, so its uniform variance s² tends to zero as well. Here and below s denotes this standard deviation rather than the tilt perturbation. With H₀=t−T we have H₀=L+O(1).

## 6. Exact comparison with this box

We now exclude every sequence of strict violations of the box formula, without requiring a rate of convergence in the preceding argument. Use independent uniform choices in G_i and write X for the sum of their costs minus T, of variance s². Each centered term of variance s_i² has squared magnitude at most q s_i². Expansion gives E X⁴≤(q+3)s⁴. Thus, for a constant c>0 depending only on q, when s>0,

    Pr(X<−c s) ≥ c.                                                           (9)

For instance interpolation gives E|X|≥s/√(q+3), hence the expected negative part is at least s/(2√(q+3)). Remove values below s/(4√(q+3)) in that part and apply Cauchy–Schwarz to what remains. Decreasing c if necessary gives (9).

For a nonbackground letter of cost at most H₀+c s, replace the chosen letter of its site by this one. Every background word in (9) now passes, since the cost removed is nonnegative. The resulting words number at least cB/q, are outside the background and are disjoint for distinct specified nonbackground letters. For M tending to infinity no such letter can exist when s>0 for large d. Indeed B/M tends to one and a 1−o(1) fraction of the background passes, since H₀ grows. When s=0 the same conclusion holds for all costs **strictly below** H₀, with every background word passing after replacement.

For bounded M there can be only O_M(1) such letters. Also only O_M(1) sites of G have more than one letter, so every background word has its cost within C_M s of T for a constant C_M. All background words pass eventually. If an outside letter at site i had cost strictly less than H₀−C_M s, then adjoining it to G_i would make the entire enlarged product pass. This would give an integer product B(1+1/b_i)>P_q(M) still below or equal to M, a contradiction. Consequently the outside costs are at least H₀+c s with at most O_M(1) exceptions in the bounded case, and every exception costs at least H₀−C_M s. In either case with s=0 all outside costs are at least H₀, giving the desired comparison immediately by monotonicity.

Suppose s>0. Put β=(−log y)/H₀ where y is the minimizing parameter in (1) for this box. Then β→1 and y is of order 1/d. Evaluate V at tilt βt. The background sum at site i gives the inequalities

    b_i exp(−β τ_i) ≤ sum_{G_i} exp(−β w_ij)
                       ≤ b_i exp(−β τ_i+O_q(s_i²)).

The first is Jensen's inequality and the second follows by integrating the log partition function twice using the bound on the squared range. The contribution to log V of the prefactor and the background terms together is at most −log y+log B+O_q(s²). The remaining log terms are at most

    sum_i log(1+a_i y exp(β(τ_i−c s))) + O_M(y s),

where the O_M term is omitted when M grows. This uses the lower bound on the background denominators and the bounded number and bounded shortfall of the exceptional letters. For sites with b_i<q we have τ_i≤√q s_i by the zero letter, and there are O_q(d) such sites. Increasing the exponents from −βc s to β(τ_i−c s) therefore costs at most

    O_q(y sum_{b_i<q} τ_i) = O_q(s/√d).

By contrast, decreasing the exponents from zero to −βc s saves at least a fixed positive multiple of s, since sum_i a_i y/(1+a_i y)=1, β→1 and s→0. This follows by integrating the derivative on that short interval. All other errors are o(s). Hence eventually log V≤log A(b), strictly when s>0. There cannot be a sequence of violations. This proves the theorem.

## 7. A simplification at equal sizes

If b_i b_j stays fixed and the two factors are spread farther apart, the product of the two corresponding linear polynomials cannot decrease on [0,1]. Indeed

    [q y+(1−y)b_i][q y+(1−y)b_j]
       = q² y²+q y(1−y)(b_i+b_j)+(1−y)² b_i b_j.

Strictly increasing their sum strictly increases the expression on (0,1), and hence the optimum if the new minimizer is interior. This applies to replacing (2,2) by (1,4) when q≥4 and d>q. In general a larger product does not automatically imply a larger optimized value. The [registered comparisons](TILTPRISM.md) distinguish these two issues.

### 7.1. A smaller product can win by a fixed proportion

This conclusion extends beyond a small numerical example. Fix any q≥3 and put α=log_q(q−1). Choose integers u→∞ with fractional parts of uα tending to zero, available by the same mesh argument as Section 2. Put

    M=(q−1)^u,    v=floor(uα),    n=u+v,    d=u.

Thus B=q^v<M and B/M→1. The box with v full sites and u singleton sites has S=(q−1)u. A box of volume **exactly M** exists, using u factors q−1. In every factorization of M into numbers from 1 through q there are no factors q, by coprimality, and at least u factors belong to {2,...,q−1}. For each such factor b, the convex chord used in (5)–(6) has strictly positive slack

    (q−1) log_q(q/b) − (q−b)/b ≥ δ_q > 0,

where δ_q is the minimum of this finite list. Singleton sites satisfy equality. Consequently every box of volume M has

    S ≤ (q−1) log_q(q^n/M) − δ_q u ≤ (q−1−δ_q)u.

By (1), the maximum among these exact-volume candidates divided by the specific smaller box value has upper limit at most 1−δ_q/(q−1). This proves a strict loss even as the two volumes become arbitrarily close in ratio. The exact-size restriction here concerns boxes. We have not optimized arbitrary sources required to attain a particular count exactly.

For q=3 the only possible representation at volume M uses u factors two and v factors one. The ratio tends to log₃ 2 + 1/4, about 0.881. This analytic example was developed after the proposed tests. It does not use them as premises.

The probability and convexity ingredients used in this argument are as in [the companion binary proof](TILTTHREE_PROOF.md). Neither proof asserts an explicit cutoff, validity for an alphabet growing with n, or an approximation to the behavior of a trained memory without independence and a specified counting rule.
