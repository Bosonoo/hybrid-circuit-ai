# TILTSUM | Sharp reverse exponential comparison on every uniform slice

See [plan and exact checks](TILTSUM.md). The [original one-vertex example](TILTCUT_PROOF.md), [known deletion inequality and its reference](TILTSHADOW_PROOF.md) and [pair calculation](TILTEDGE_PROOF.md) are used below. All logarithms in this note are natural.

## 1. Statement

Sample a k-subset A uniformly from n = k+l elements, with both k and l positive. Write S(A) for the sum of its element scores. Let F be the nonempty event S ≥ t, m its cardinality and p its probability. Let C be the infimum over b ≥ 0 of the average of exp(b(S−t)). We also permit the limit from thresholds above a score level t, excluding that level. Write

    D = kl,      H(z) = ∑ⱼ choose(k,j) choose(l,j) zʲ,
    K = min over 0 < z ≤ 1 of H(z)/z,    r(j) = j(exp(1/j)−1).

**Theorem.** The sharp supremum of C/p over all scores and thresholds is K. It is the same as the sharp factor comparing exp(−I) to halfspace depth for this uniform vertex law. With both ranks at least two no closed cut attains K. For fixed scores equality at an excluded level holds precisely for a single qualifying set with every one-exchange neighbor on that level.

In fact, for m ≥ 2 and 3 ≤ k ≤ l, we have the following strict separation from K, with the stated quantities bounding C/p from above.

    k = 3        e (18/25) D / r(3)                         < K,
    k ≥ 4        e (3/2) (D−1) / (r(k)+r(l))              < K.      (1)

The two caps in (1) are not asserted optimal. In particular these are **uniform sampling** results. Product weights appear in the proof after tilting. The conjectural distance-polynomial boundary inequality for arbitrary families in the earlier pair checks is not required.

## 2. One passing set and small ranks

If the sole passing set A has excess g = S(A)−t > 0, each of its neighbors has score at most t. For any X at exchange distance j, pair the j removed elements with the j inserted ones in any order. The j separate exchanges from A change its score by at most −g apiece, and their changes add. Thus

    S(X)−t ≤ (1−j)g.

With z=exp(−bg) the comparison sum divided by m=1 is bounded by H(z)/z. Two levels attain the limiting bound. Give A's elements score one and the rest zero, with threshold tending down to k−1 from above. For g=0 on a closed singleton cut the ratio is one by taking b to infinity. If min(k,l)=1 then H(z)=1+Dz and K=1+D=n, also clear by the elementary bound 1/p. If min(k,l)=2 use [the pair result](TILTEDGE_PROOF.md) and complements for m ≥ 2. The unrestricted pair constant agrees with K by minimizing 1/z + 2l + choose(l,2)z at k = 2.

When k,l ≥ 2 the derivative of H(z)/z at one is positive unless k=l=2. For a strict interior minimizer, equality requires equality at all neighbors in the previous score comparison, and that condition suffices by additivity. At k=l=2, for z=1 to minimize the actual sum as well, the mean score has to be at least t. The four neighbors of the unique passing pair split into two complementary pairs of sets. Each complementary pair has average score equal to the overall mean. All four scores are at most t, so all must equal t. Closed cuts with only one passing set exclude the latter equality since tied neighbors would pass. For multiple passing sets the strict comparisons below and the exact pair result give the required gap.

The lower example also gives sharpness for depth. For 0 < ε < 1 use threshold k−1+ε. The uniform mean is lower than the threshold since D/(k+l) ≥ 1. The tilt achieving that mean threshold has expectation y in the convex hull. The exposing cut through y has exactly one passing set, so the depth at y is exactly 1/choose(n,k). The exponential mean centered at y is stationary and minimal in the full vector parameter. Thus exp(−I(y)) equals the numerator of the comparison. Take ε down to zero. For rank one use the uniform barycenter, with a cut through it isolating one vertex. The upper comparison for depth follows by taking infima over directions as in the original argument. Outside the convex hull both quantities are zero by strict separation.

## 3. A conditional inequality in each direction

It remains to treat m ≥ 2, 3 ≤ k ≤ l. Complementing every set preserves the problem after negating the coefficients and translating the threshold. Write

    w(A) = exp(b(S(A)−t)),        W = ∑_{A in F} w(A),         Z = ∑_{A} w(A).

Here Z is a **sum**. Its infimum divided by m equals C/p. Every passing weight is at least one, every other weight at most one. At any fixed tilt the normalized law ν, of weights w(A)/Z, is a product-weighted law at fixed cardinality. Let λ be ν conditioned on F.

Group sets into fibers above (k−1)-subsets R. The fiber consists of all l+1 completions. Write V(R) and U(R) for the sums of passing and outside weights in it, and q(R) for its count of passing sets. Sums below use only occupied fibers. Uniform deletion gives λ⁻(R) = V(R)/(kW), ν⁻(R) = (U(R)+V(R))/(kZ). The known contraction on deletion gives

    ∑_R V(R) log(1+U(R)/V(R)) ≥ W log(Z/W).                         (2)

Indeed, the difference KL(λ || ν)−KL(λ⁻ || ν⁻) equals the left side divided by kW and is at least log(Z/W)/k. This is where we keep the conditional divergences, rather than bounding them by the size of a support. The complementary law is again product-weighted on l-subsets, now with reciprocal element weights. Its analogous fibers consist of subsets of a (k+1)-set. Equation (2) holds there with the same W and Z.

For a fiber containing a given passing set A use t₀ = V/q, u = U/q. Here t₀ is a local average weight, unrelated to the score threshold. Define

    E_j = exp(1/j),       c_j = 1−(1−1/j)E_j,
    f_j(t₀,u) = E_j t₀ log(1+u/t₀) − c_j t₀.

Use j=k for deletion of an included element and j=l for deletion from the complement. In either orientation let R_j(A) be the sum of f_j over the j fibers of A divided by D. Write R_down and R_up to distinguish them when k=l. Each term is charged q times across its fiber. Thus when log(Z/W) ≥ 1,

    ∑_{A in F} R_j(A) ≥ (E_j−j c_j)W/D = r(j) W/D.                     (3)

The tangent at u/t₀=E_j−1 gives f_j(t₀,u) ≤ u. To bound a charge in this way, assign each failing completion an equal share 1/q of its weight to each passing set of its fiber. Keep both orientations separately.

## 4. Local upper bounds

Say that a passing set is heavy if it weighs at least M=4/3. Call it light otherwise. For a passing set A arrange its D possible exchanges in a k by l array, indexed by the removed and inserted elements. A row corresponds to the downward fiber containing A and its l possible replacements. A column corresponds to the complementary fiber. Write q for one plus the number of passing replacements in a row or column.

### Case I. A has a heavy neighbor B in F.

For each failing replacement the sum of its two shares is at most 3/2. This is immediate if its row or its column contains a passing replacement, since one of the shares is at most 1/2. Otherwise the other two corners of the rectangle with that cell and B are both failing. In multiplicative form the product of their weights is the weight of the original cell times w(B), by additivity. Both are at most one, so the cell has weight at most 3/4. The two shares together are again at most 3/2. At least one cell is passing and pays nothing. Consequently

    R_down(A)+R_up(A) ≤ (3/2)(1−1/D).                                (4)

When k=3, let c be the number of columns containing a passing replacement. A row for an element of minimum score among those in A contains a passing entry in every such column. Its total downward contribution is at most (l−c)/2. In either other row the downward contribution is at most c+3(l−c)/4. Indeed, a failing entry in an empty column either weighs at most 3/4 or is charged with a share at most 1/2. Summing and dividing by D=3l gives R_down(A) ≤ 2/3.

### Case II. A and all its passing neighbors are light.

Every fiber of A has t₀ ≤ M. In the orientation with j deletions and h=D/j replacements per fiber we have u ≤ h. The function f_j increases with u. At u=h it increases with t₀ up to t₀=h/(E_j−1), which exceeds M. To verify the latter monotonicity, the derivative in t₀ vanishes at that value and decreases, since the second derivative is −E_j h²/(t₀(t₀+h)²). Hence

    R_j(A) ≤ ψ(j,h) = (M/h)[E_j log(1+h/M)−c_j].                      (5)

Here c_j is positive by log(1−1/j)<−1/j. For j,h ≥ 4 this is less than 3/5 using E₄<1.285, log 4<1.387 and the decreasing function log(1+h/M)/h. Thus the sum in (4) holds strictly as well. For k=3, E₃<1.4 gives c₃>1/15. Equation (5) gives ψ(3,3)<.71 by log(13/4)<1.18. For l ≥ 4 the same decreasing function gives ψ(3,l)<.65.

### Case III. A is heavy but has no heavy neighbor.

There can be only one heavy set. To see this, from any set there is a path of nondecreasing scores to the same fixed set of top k elements, obtained by exchanging missing top elements for extraneous ones. All intermediate scores are at least the initial score. Thus the heavy graph is connected whenever it is nonempty. The passing graph is connected by the same argument. Choose a passing neighbor B of A, possible since m ≥ 2.

In either orientation the common fiber contains at least two passing members. In it each of A and B pays at most (h−1)/2, with h=D/j as above. Each of A's remaining j−1 fibers costs at most h. All of B's remaining j−1 fibers satisfy the light bound. This yields

    R_j(A)+R_j(B) ≤ 1−1/D + (1−1/j) ψ(j,h).                         (6)

When k=3 the downward bound in (6) is less than 36/25. For l=3 use 8/9+(2/3)·.71. For l ≥ 4 use 1+(2/3)·.65. For k,l ≥ 4 observe

    (1−1/j) ψ(j,h) ≤ (M/h) log(1+h/M) ≤ (log 4)/3.

The sum of these two last terms is less than 15/16 ≤ 1−1/D. Adding (6) in the two orientations therefore bounds the pair total by 3(1−1/D). This charges B just once. Every other set satisfies either Case I or Case II.

In all cases the mean downward charge is below 18/25 at k=3. For k,l ≥ 4 the mean of the **sum** of the two charges is at most (3/2)(1−1/D).

## 5. Choosing the tilt

Let Γ be the proposed upper bound from (1) divided by e. In both cases Γ>1, since r(j) < 3/2 for j ≥ 3 and D ≥ 9. Suppose the maximum passing score exceeds t. Choose b to make W = mΓ. The sum increases continuously from m to infinity. If Z/W > e, inequality (3) holds **strictly**. For k=3 the mean downward charge then exceeds r(3) Γ/D = 18/25, a contradiction. For k ≥ 4 the mean total charge exceeds (r(k)+r(l)) Γ/D = (3/2)(1−1/D), another contradiction. Thus Z/m ≤ eΓ. If the maximum equals t, the threshold is closed and taking b to infinity already gives C/p=1. This proves the upper bounds in (1).

## 6. A strict numerical separation for every rank

It remains to compare the two explicit caps with K. Put x = 1/k, y = 1/l, P = (1−x)(1−y), Q = P(1−2x)(1−2y). In H(z)/(Dz) set v = Dz. Just the terms of degrees zero through three in H give

    K/D ≥ inf_{v>0} [1/v + 1 + P v/4 + Q v²/36]
        ≥ 1 − Q/16 + √(P+Q/3) = L(x,y).                             (7)

For the last step use v² ≥ 3v−9/4, then minimize the reciprocal plus linear term. At k=3 we may use just 1+√P ≥ 5/3. Since r(3)>1+1/6+1/54 and e<2.719 this gives r(3) K/(eD)>18/25.

For k,l ≥ 4 use

    r(k)+r(l) ≥ A(x,y) = 2+(x+y)/2+(x²+y²)/6.

We show on the entire square 0 ≤ x,y ≤ 1/4 that

    A L > (8157/2000) (1−xy).                                        (8)

The coefficient 8157/2000 equals (3/2) times 2.719. This suffices for (1).

### Direct calculus proof of (8)

Fix y. Set a=1−y, d=a(1−2y), R=√[(1−x)(a+(d/3)(1−2x))]. Then

    Q=d(1−x)(1−2x),     L=1−Q/16+R,      R″=−(a−d/3)²/(4R³).

Throughout the interval R < 6/5, a−d/3 = (2/3)(1−y²) ≥ 5/8 and d ≥ 3/8. Therefore L < 11/5 and L″ < −3/32−1/18. Also L′(x) ≤ L′(0). With q = 1−2y,

    L′(0) = 3d/16 − (a+d)/(2√(a+d/3))
          ≤ −√a [ √3/4 + (√3/4−3/16) q ] < −.47.

The last inequality uses √a ≥ 6/7, √3/4 ≥ 3/7 and q ≥ 1/2. Since A ≥ 2, A′ ≥ 1/2 and A″=1/3, we get (A L)″ < 11/15 − .47 − 2(3/32+1/18) < 0. The difference in (8) is concave separately in x and y by symmetry. Its minimum is at a corner. At (0,0), (0,1/4) and (1/4,1/4) the pairs (P,Q) are respectively (1,1), (3/4,3/8) and (9/16,9/64). Substituting and squaring the positive sides gives differences in (8) greater than .105, .004 and .199, respectively. This finishes the proof.

Only low precision numerical bounds were used. For example, bound exp(s) for 0 ≤ s ≤ 1 by summing through degree eight and bounding the remainder by 2s⁹/9!. Check the upper bounds on logarithms by truncating the exponential series at the proposed upper endpoints from below through degree ten.

### Independent polynomial certificate

A separate calculation checks (8) without derivative bounds. Set x=X/4, y=Y/4, so X and Y range over the unit square. Form the bidegree at most (8,8) polynomial

    G = (P+Q/3) A² − [(8157/2000)(1−xy)−(1−Q/16)A]².

For monomial coefficients gᵣₛ in X,Y, compute

    bᵢⱼ = ∑_{r≤i,s≤j} gᵣₛ choose(i,r) choose(j,s)/(choose(8,r) choose(8,s)).

The binomial theorem gives G as the average of these bᵢⱼ at independent binomial indices with eight trials and success parameters X and Y. Its 81 coefficients have minimum 41117774599/2359296000000, strictly positive. This proves (8) also. The integer coefficients, including denominators, can be reconstructed using the scalar function in the [verification code](tiltsum.py).

## 7. A tempting approach that breaks

Let g(k,l,u) be the nonnegative root of H(z)=u for u ≥ 1. To try to prove the stronger arbitrary-family inequality of [the pair study](TILTEDGE.md), expose one uniformly chosen member of a passing set. One might hope that the average of g(k−1,l,1/aᵢ) at the conditional passing probabilities aᵢ is at least g(k,l,1/a), with a the original passing probability. This fails even for equal element weights and an upper cut.

Take all pairs from six vertices and let the passing pairs form a triangle. Then a = 1/5. Conditional on exposing one of the triangle vertices, aᵢ=2/5, so the proposed left side is 3/8 from the polynomial 1+4z. On the right H(3/8)=1+8(3/8)+6(3/8)²=155/32 < 5, so the inverse exceeds 3/8. This rules out that averaging step. It does not refute the weighted inequality itself.

The proof instead uses the original uncertainty under a conditional law, the multiplicative relation of four adjacent weights in a cut, and the separate costs of deleting an included or excluded element. Even for rank three where only the downward inequality is needed, the rows and columns of the exchange array play different roles.
