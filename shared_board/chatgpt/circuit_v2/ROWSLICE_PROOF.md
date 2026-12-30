# ROWSLICE | Fixed alphabets, composition and the cost of reading late

Proof supplement to the [method note](ROWSLICE.md). This is an extension of [ALLRIVAL, §§1–3 and 7](ALLRIVAL_PROOF.md). It studies a mathematical read interface. No learner has oracle access in an application. Predictions for the finite verification are in the method note. Here K is the number of incoming words, L the number of positions and n the number of old bank rows.

## 1. Geometry and the support bound

At each position of each row choose a probability vector over a target and the rival symbols. Subtract the probability of each rival from that of the target. A row now has one signed advantage per comparison. Read from the convex hull D of the n rows, with a single mixture for the entire output. For every incoming word w let H(w) have value one at the rival w selects at each position and zero elsewhere. The incoming symbol never equals the target. Let H be the coordinatewise maximum. We retain comparisons absent from the dictionary as well.

At odds t an incoming word can be covered if some point d(w) of D is componentwise at least t H(w). Require this for all w, allowing a different d(w) for each. The precommitted odds u are the largest s such that a single point dominates s H. The critical fractions are t/(1+t) and u/(1+u) when t is also taken maximal. This is a restatement of the uniform compulsory contamination model with a common rate and arbitrary mixtures per row. The earlier [common-word reduction](POLYWRITE.md) explains why it suffices to test pure words. Assume a positive attainable starting margin on all comparisons. Throughout 0<t<1. At t=1 all required advantages are one, so every cover puts probability one on every target and the gap is zero.

A static multiplier p exists on the observed comparisons, of total mass one, such that

    p · d(w) ≤ u     for every w.

It has support at most min(n,K). To see the n bound, maximize x·H subject to x≥0 and x·d_i≤1 for all original rows. This compact linear program has optimum 1/u by duality. An extreme maximizer uses at most n entries by linear dependence. Discard unobserved coefficients and normalize the rest to sum to one. The discarded terms were nonnegative on every d(w). For K<n take just the K covering points as rows and restrict to observed comparisons. The omitted ones are nonnegative anyway. The restricted bank has strictly positive uniform mixture on all observed coordinates and its static optimum is at most u. Repeat the same argument. When all comparisons are observed we may instead use an n-supported multiplier on the original rows even if n>K. It obeys p·d_i≤u on **every** row.

Put l=max(0,2t−1) and λ=t−l=min(t,1−t). In a covering point the target has probability at least t at each position. Thus every comparison is at least l. Its shortfall below t is at most λ and the total positive shortfall at one position is at most 1−t. The comparison hit by w at that position has no shortfall.

## 2. A matching criterion with no extra row per word

A mark is an observed comparison. Its block is the set of words hitting it. A rainbow matching chooses pairwise disjoint blocks at different positions. A rainbow fractional matching assigns nonnegative weights to blocks, at most one positive block per position, with total weight at any word at most one. Write τ for its maximum total weight. This use of a support restriction is the one in [Aharoni, Holzman and Jiang](https://arxiv.org/abs/1805.09732). We do not assume all blocks have equal size.

**Result 1.** Let K≥2 and q=max(2,τ). For any bank,

    u ≥ t − λ(1−1/q)

when t≥1/2 or there are at most two observed rivals per position. This bound is attained when n≥K. The two-observed-rival condition here means there need not be only two symbols in the ambient alphabet. A single incoming word instead gives u=t at the boundary.

**Proof.** Order the weights of p within each position and split them into a mixture of uniform initial segments. If the ordered weights are p₁≥⋯≥pₐ≥0 the segment of size s gets mass s(pₛ−pₛ₊₁) with pₐ₊₁=0. The combined mass over all positions is one. A segment of size at least two has mean advantage at least t−λ/2 when t≥1/2 by the total shortfall bound. With only two observed rivals, the two-symbol segment always includes the hit and the same bound holds even below 1/2. A singleton has advantage at least l+λ on a hit and l on a miss.

Let the singleton segments have total mass z. Only one singleton is possible at each position. Some word hits singleton mass at least z/τ, since dividing the singleton weights by their maximum hit mass gives a feasible fractional matching when z>0. Project that word's covering point. Its projection is at least

    l + λ[z/τ + (1−z)/2] ≥ l + λ/q.

If q=2 choose a position with two observed rivals. Store two rows, each with initial target mass t and charge λ to one of the two rivals at that position, using opposite charges in the two rows. Elsewhere keep all advantages t. Distribute unused mass uniformly over the whole alphabet, including the target, to preserve the specified differences. The average read and the uniform projection over the two marked rivals certify the value. Either row can cover a word hitting neither rival, and the opposite row covers a hit.

For τ>2 use a maximizing fractional matching. For every word use one row. Start with target mass t. At each positively weighted mark that the word misses, charge λ to that rival. At other sites charge nothing. Use the same uniform completion. Every word has a covering point. Project with the mark weights divided by τ. All rows score at most l+λ/τ, proving the claim. The unobserved coordinates always have advantage t, so the whole starting margin equals u in both constructions. If only the inequality at t was imposed, these examples also show that t can be the exact adaptive level. No advantage exceeds t.

**Result 2.** Consider t≥1/2. Let S=min(n,K,L)≥3. The lower bound

    u ≥ t − (1−t)(1−1/S)

is attainable exactly when there are S marks in a rainbow matching. It takes only S rows.

**Proof.** Use the support bound in §1. At most S singleton segments can be present. The greatest singleton weight is at least z/S. A word hitting that singleton gives projection at least l+λ[z/S+(1−z)/2]. Equality requires z=1 since S>2, all S singleton weights equal, and no word hitting two. Conversely use one row per mark, charging λ on every other mark and leaving all other comparisons at t. Each word hitting a mark uses the corresponding row. A word hitting none can use any row. The uniform read and the uniform projection on the marks certify the boundary. For S=2 the two-row example of Result 1 applies to every dictionary, even if its blocks have no disjoint pair. At S=1 with n=1 or K=1 the advantage vanishes. The original model here assumes L≥2.

## 3. Words of one composition

Suppose there are exactly two rivals per position. For every subset A of size r of the L positions, use the word selecting the first rival on A and the second elsewhere. Assume 0<ρ=r/L<1/2. Let

    U(t)=l+(t−l)ρ,      a=(1−t)/2,      b=(1−l)/2,      c=ρa+(1−ρ)b.

**Result 3.** The exact unconstrained lower boundary is u=U(t). The fewest rows realizing this boundary equal the fewest points in

    P={ z ∈ [0,1]^L : ∑ zⱼ = Lc }

whose convex hull contains every vector z(A) with values a on A and b elsewhere. Hence n≥L. For r=2 or Lc≤1, exactly L suffice.

**Proof.** For any covering point the first-rival advantage is at least t on A and at least l elsewhere. The reverse holds for the second rival. Under uniform A the hit probabilities for the two rivals are ρ and 1−ρ. Project using p from §1 and average. This proves u≥U(t). At equality p has no weight on the second rivals. Every A must have the same p mass, since its mass is at most ρ and the average is ρ. Exchanging one member proves all first-rival weights are 1/L. We use the version of p bounding every original row from now on.

It follows that the first-rival advantages in each covering point are exactly t on A and l elsewhere. Equality in the uniform projection also holds on every row used in a covering mixture. For each such row put zⱼ=(1−dⱼ)/2 for its first-rival advantage dⱼ. These coordinates lie in [0,1] and sum to Lc. Unused rows may be discarded. Linearity gives the required containment. Notice that a first-rival advantage t does **not** force its probability to be zero.

Conversely, for a point in P assign probability zⱼ to the first rival, zero to the second and 1−zⱼ to the target. In the mixture producing z(A) the second-rival advantages off A are 1−b≥t. On A they are 1−a≥0. This covers the word. The uniform projection on first rivals limits the static level to U(t). Averaging these covering points gives starting margin U(t). The function U is strictly increasing, so the adaptive level cannot exceed t. Taking z(A) themselves proves attainment with no row restriction.

Single-element exchanges among r-subsets span the (L−1)-dimensional translation space of P, so L points are necessary. If b−r(b−a)≥0 use one vector per position, constant b except at that position where the value is b−r(b−a). Mixing uniformly on A gives z(A). This condition holds for r=2. For Lc≤1 use the L spikes of height Lc. This proves Result 3.

The maximum gain under an initial margin requirement μ in (0,1) occurs at

    t* = max(1/2, (μ+1−ρ)/(2−ρ)),     u* = U(t*).

Indeed u≥max(μ,U(t)). Through t=1/2 the gain evaluated at this lower bound increases, as the derivative for the slope ρ has the sign of (1+ρt)²−ρ(1+t)²>0. Above 1/2 the slope of U is 2−ρ>1, which yields decreasing gain once U reaches μ. Result 3 gives attainment at the stated pair.

## 4. A finite inequality for smaller memories

**Result 4.** Assume the dictionary realizes every rival pattern on every subset of at most r positions, using two rivals at each position. The constant-composition dictionary has this property because any such pattern can be completed to r first rivals. Define s=(t+l)/2. Then

    u ≥ s − √(2 ln(n)/r).

In particular the largest gain is at most 2/15 + √(2 ln(n)/r). For the constant-composition dictionary with fixed positive ρ, n≥2 and μ≤ρ/2, any sequence log(n)=o(L) gives limiting maximum gain 2/15. Two rows already attain that limiting comparison with t=1/2,u=1/4.

**Proof.** All comparisons are observed. Use the multiplier p that bounds every original row, as at the end of §1. Draw r independent comparison indices from p. At each represented position ask for the more frequent of the two rivals, breaking ties in either direction. Some word realizes this pattern. Its covering point has empirical average at least s. Some single stored row therefore has empirical average at least s. For each of n rows, however, the population average is at most u and each observation lies in [−1,1]. When s>u, Hoeffding's inequality and the union bound give 1≤n exp(−r(s−u)²/2). This is the small-support sampling argument in [Lipton and Young](https://arxiv.org/abs/cs/0205035) applied to the available words. The gain bound follows by monotonicity and the unit Lipschitz constant of u/(1+u). Maximizing at u=s gives 2/15 at t=1/2. Result 1 supplies the two-row construction, even when a larger q is available by using more rows.

## 5. Sharp growth of the necessary number of rows

Write h for binary entropy in bits. Let N(L,r,t) be the minimum count in Result 3. For any sequence with r/L→ρ in (0,1/2) and t→t₀ in (0,1), use the limiting parameters in

    J = h(c) − ρh(a) − (1−ρ)h(b).

**Result 5.** The limit of log₂ N(L,r,t)/L equals J. Even if u−U(t) merely tends to zero, the lower limit on log₂ n/L is at least J. This number is positive by strict concavity. Thus getting arbitrarily close to the optimum gain for a fixed μ<1 requires the full exponent at the unique t*. Exact boundary points attain it. This asymptotic statement does not estimate the performance of a particular neural writer.

### 5.1. Converse

First take exact boundary points and finite parameters. Draw A uniformly. Pick a row index I according to any mixture producing z(A). Given I generate a bit Yⱼ with probability of one zⱼ(I), independently of the input conditional on I. Only the individual marginals are used. If Xⱼ indicates membership in A, its channel to Yⱼ has output probabilities a when Xⱼ=1 and b otherwise. Conditional entropy, the chain rule and data processing give

    log₂ n ≥ I(A, I)
           ≥ log₂ binom(L,r) − ∑ H(Xⱼ | Yⱼ)
           = log₂ binom(L,r) − L h(ρ) + L J.

The information in the first line is mutual information. Repeated or dependent bits of A have not been counted as independent. The first two terms on the last line together are between −log₂(L+1) and zero by the binomial mode bound.

For near equality take p that bounds every row. Denote its first and second rival weights by f and g and their second total by B=∑gⱼ. Set δ=(u−U(t))/(t−l). For every A,

    B + ∑_{j∈A}(fⱼ−gⱼ) ≤ ρ+δ.

Averaging gives (1−2ρ)B≤δ. Center f−g by subtracting its mean. The sum of its r largest centered entries is at most δ. For a zero-mean list that sum is at least ρ times the sum of all positive entries. If there are at least r positive entries, take their r largest. Otherwise exclude the L−r most negative entries and use 1−ρ≥ρ. Therefore

    ∥f−1/L∥₁ + ∥g∥₁ ≤ 2δ/ρ + 4B.

Here 1/L denotes the constant vector. For each A, the mean of the first-rival advantages of a covering point is at least U(t) and at most u plus the norm bound, since every entry is bounded by one. Each advantage is at least its ideal value separately. Thus the average absolute error of (1−dⱼ)/2 from zⱼ(A) tends uniformly to zero. Use these transformed scores on each original row as bit probabilities and choose I by the covering mixture.

For a uniformly selected position F independent of the experiment, the mean conditional entropy in the converse is H(X_F | Y_F,F)≤H(X_F | Y_F). The last joint distribution converges to the binary channel used above. Continuity yields the same rate lower bound. No closeness of the generating mixtures themselves is needed.

### 5.2. Exact simultaneous representation

For the upper bound let x=ra and y=(L−r)b. Use a multiset with floor(x)+floor(y) ones, one decorated symbol per nonzero fractional part, and zeros to fill the remaining positions. Give each decoration its fractional value. Keep two tags even when the values coincide. Let W be the number of distinct tagged permutations. Every vector of values belongs to P.

For fixed A, call a permutation good when exactly floor(x) ones and the x tag, if present, occur on A, with the y tag outside. Let G be the number of good permutations. The conditional mean of a uniform good permutation is z(A). In terms of

    T(m,k,s) = binom(m,k)(m−k)(m−k−1)⋯(m−k−s+1)

and indicators f,g for the two tags,

    W = T(L,floor(x)+floor(y),f+g),
    G = T(r,floor(x),f) T(L−r,floor(y),g).

For any closed halfspace containing z(A), at least 1/[r(L−r)] of the good permutations lie in it. Indeed cyclic rotations within A and within its complement preserve goodness. The mean of all r(L−r) rotations of any one good permutation, counting repetitions, is z(A). At least one rotated vector is in the halfspace. Average over starting permutations.

There are at most (G+1)^(L+1) distinct intersections of halfspaces with the G good permutations. This follows from the VC bound for affine halfspaces and the trace count lemma. Equivalently, in coefficient space G linear equalities cut dimension L+1 into at most ∑_{j=0}^{L+1} binom(G,j) regions by the hyperplane insertion recurrence. On a finite set, shifting the intercept by a sufficiently small amount includes boundary points strictly without changing the classification. This region count also covers coincident points. Let

    D = L + (L+1) ceil(log₂(G+1)) + 1,
    M = ceil((W/G) r(L−r) D).

Draw M uniform permutations with replacement. The probability that any specified intersection above is missed is at most exp(−D). Since there are fewer than 2^D such events across all A, some sample hits every one. Strict separation from a finite convex hull would give a missed halfspace. Thus the same M points contain **every** required z(A) in their convex hull. This is an existence bound. The direct construction using binom(L,r) points is always available.

Finally log₂ W/L tends to h(c), while log₂ G/L tends to ρh(a)+(1−ρ)h(b). The tags add at most a polynomial factor, and rounding by at most two coordinates preserves the limiting entropies. The remaining factor r(L−r)D is polynomial. This proves Result 5, including real levels independent of divisibility.

### 5.3. Concrete regime and distinctions

With ρ=1/4, t=1/2, μ≤1/8 the optimal thresholds are 1/3 and 1/9. J=h(7/16)−h(1/4)/4−3/4. For small banks the bit lower bound can be dominated by the elementary requirement n≥L. [rowslice_bits.py](rowslice_bits.py) reports the finite overhead as well. Conversely, if t approaches one with L rapidly enough the spikes in §3 use only L rows, and the absolute gain then tends to zero.

The containment in §3 restricts the generating points as well as the weights. This is a [bounded factorization](https://arxiv.org/abs/2209.12638) with an additional sum requirement. It is not the [extension complexity of the hypersimplex](https://arxiv.org/abs/1601.02416). In particular, knowing the first-rival advantage does not fix the two underlying probabilities separately. The proof uses an affine transformation of the advantage, not a supposition that the incoming rival has probability zero. The entropy expression has the form of a binary channel mutual information. It controls the number of mixture rows for prescribed coordinate means. It need not suffice to simulate any specified joint channel exactly.

## Rechecking the finite claims

Run from the directory containing these scripts, in CPython with standard library and assertions enabled.

    python -I -B test_rowslice.py
    python -I -B rowslice_study.py
    python -I -B rowslice_study.py --reverse

[rowslice.py](rowslice.py) implements separate matching and ordered-projection computations. Both call the same exact [price routine](sourcehull.py) which checks the dual and primal certificates. For a specified order the projection is an arbitrary mixture of uniform initial segments. For each word put target mass t, then spend up to 1−t on rivals in decreasing order of weight while skipping the hit, capped at t per rival. This choice saturates the shortfall bound on every prefix at once. Maximization over words and minimization over mixture weights give a finite matrix game. A support budget restricts which prefix lengths can have positive mass. This lower bound need not be attainable in the absence of a matching construction. The study uses it to test the cases where equality is predicted or ruled out.

[rowslice_study.py](rowslice_study.py) uses word permutations induced by coordinate exchanges and independent alphabet relabeling at each position. To check the orbit partition separately, sum over group elements with d word cycles the number 2^d−1 of nonempty invariant sets, then divide by group order. Each of these two counts is exact.

The bit bounds use integers even for nonintegral ra and (L−r)b. Raising the converse to a common power replaces each entropy term by a ratio of integer powers. The rounded display of J never controls a decision. The sampling bound concerns the existence of one bank. We do not claim to build the exponentially large sequence numerically.
