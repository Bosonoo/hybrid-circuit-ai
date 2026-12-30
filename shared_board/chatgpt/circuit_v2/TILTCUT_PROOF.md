# TILTCUT | A reverse exponential tail bound from a cut at half mass

Derivation for the [finite study](TILTCUT.md). The motivation was to remove arithmetic restrictions in the row-count question of [ROWSLICE](ROWSLICE_PROOF.md), including when row requirements have many distinct values. The argument below uses a different measure for each cut. It does not assume the supporting functional of a discrete depth region is unique or differentiable.

## 1. Finite tails

Let Ω be a nonempty finite set of vectors. Use the uniform law on Ω. For a linear score v and threshold t let F consist of the points with v·x≥t. Set

    p=|F|/|Ω|,   Z(b)=mean exp(b(v·x−t)),   C=inf Z(b) over b≥0.

**Lemma 1 (boundary comparison).** Always p≤C≤1. For 0<p<1/2 pick b>0 for which the law ν proportional to exp(b(v·x−t)) gives F mass 1/2. Such a b exists since the finite sum is continuous and the mass tends to one. For x outside F, ν(x)≤1/(|Ω| Z(b)). Thus if interpolation from two independent ν samples gives

    1/4 ≤ ∑_{x outside F} ν(x) c(x),     ∑_{x outside F} c(x) ≤ D |F|,

with c nonnegative, then C≤Z(b)≤4Dp. The same conclusion holds if c comes from another proof of these two inequalities. The cases p≥1/2 and p=0 are immediate for D≥1 (in the latter case let b grow without bound).

**Proposition 1.** On all binary vectors of length d take D=d, d≥1. On all k-subsets of a d-set represented by indicators take D=k(d−k), 0<k<d. In both cases

    p ≤ C ≤ 4Dp.

Proof. For independent X,Y from ν, condition on their intersection and union. The ordered pair is now uniform on the compatible partitions of the differing sites since the sum of the two scores is fixed. For the cube, move from X to Y by flipping the h differing sites in uniform random order. Each intermediate point, conditional on the fixed data, has the same distribution as X by bit symmetry. Given the current point and fixed data at a specified step, the next flip has the uniform marginal distribution among the h differing sites. One way to see the latter is to fix the entire order first. The intermediate bits are then still uniform.

For a slice the difference consists of 2h sites. Permute the h departing sites and the h entering sites independently, and exchange in order. At each fixed step the intermediate h-subset of the 2h sites is uniform by permutation symmetry. Conditional on this intermediate point and the original intersection and union, the next exchange is marginally uniform over the h² pairs, since the stabilizer of the point acts transitively on them. These statements concern one step conditional on the point, not a Markov property conditional on the path.

Let c(x) count neighbors in F by a flip or a single exchange. In either setting, the expected number of directed crossings into F, conditional on the fixed data for h>0, is at most

    E[1_{X outside F} c(X) | data] × h/h        (cube)
    E[1_{X outside F} c(X) | data] × h/h²       (slice).

The zero-step path contributes zero. A crossing is necessary on the event X outside F and Y in F, of unconditional probability 1/4. Each feasible vertex has at most D neighbors outside. Lemma 1 applies. This proof concerns all orientations, ties included.

## 2. Bases and a walk under external fields

Suppose a Markov matrix P reversible under ν has Poincaré gap at least g>0, and the sum of the off-diagonal entries in any column is at most B. Applying the Poincaré inequality to the indicator of F gives

    g/4 ≤ ∑_{x outside F} ν(x) P(x,F).

Use c(x)=P(x,F)/g in Lemma 1. Thus D=B/g suffices, taking a maximum with one to include the trivial cases. Only the gap and column bound at a balancing tilt are needed for this cut. A bound at zero tilt alone does not suffice.

**Proposition 2.** The same 4k(d−k) factor applies to all bases of any rank-k matroid on d elements with 0<k<d, with uniform reference measure. To see this, the reweighted law on bases is proportional to the product of the positive weights exp(b vᵢ) on the selected elements. Its generating polynomial is strongly log-concave by the matroid result and positive variable scaling. Delete a uniformly chosen basis element, then complete the remaining set to a basis with probability proportional to the resulting weight. This reversible walk has gap at least 1/k by [Anari, Liu, Oveis Gharan and Vinzant, Theorem 1.1 in the preprint](https://arxiv.org/abs/1811.01816), [published version](https://doi.org/10.4007/annals.2024.199.1.4). For each column there are at most k(d−k) distinct off-diagonal incoming neighbors. Each requires deleting a particular element, so each transition is at most 1/k. This proves the claimed factor. No sampling algorithm or approximation of a partition function is needed.

## 3. Halfspace depth and sharp order

For y in conv Ω let α(y) be the least reference mass of a closed halfspace containing y. Write I(y) for the Cramér transform, the supremum over θ of θ·y minus the logarithm of the uniform mean of exp(θ·x). Use natural logs here. Over all linear cuts through y the infimum of C is exp(−I(y)), by absorbing b into the score vector. An arbitrary containing closed halfspace can be moved inward to pass through y. Consequently

    exp(−I(y))/(4D) ≤ α(y) ≤ exp(−I(y)).

For an interior point or a point on a face this uses the same proof. For example, on the full cube the transform is the sum of coordinate entropy deficits in nats. The lower bound follows multiplicatively even for non-product slices and the matroid law above. [Hayakawa, Lyons and Oberhauser, Theorem 14](https://doi.org/10.1007/s00440-022-01186-1) now gives a sufficient sample size of ceil(12 d D exp(I(y))) for independent points to contain y with failure probability less than 2^(−d). If the containment probability is at least 1/2, hitting a least-mass halfspace gives the necessary bound exp(I(y))/2 by a union bound. The sufficient size may greatly exceed this necessary size.

For sharp order, fix a vertex and its D neighbors in the cube or uniform slice. Take y equal to ε times the vertex plus (1−ε) times the average neighbor, 0<ε<1. On the cube use the origin with score minus the number of ones, on the slice use overlap with the selected k-set. The halfspace through y in that direction contains exactly the chosen vertex. Hence α=1/|Ω|. For any probability law λ on Ω with mean y, Jensen's inequality gives

    |Ω| exp(−I(y)) ≥ exp(entropy of λ in nats).

Indeed restrict the exponential sum to the support of λ and apply weighted AM–GM after dividing each summand by its probability. Use the displayed vertex-neighbor mixture to get exp(−I(y))/α(y)≥D^(1−ε). Taking ε down to zero proves the necessity of the order D, also for the original tail bound since its C is at least exp(−I). At the limiting closed threshold the neighbors join the event, so the one-sided limit is essential.

No analogous polynomial-in-dimension guarantee holds for every uniform finite support, even in the binary cube. Take one vertex with first bit one and N vertices with that bit zero. Test first bit ≥ ε. As ε decreases to zero from above the probability stays 1/(N+1) while the best exponential bound tends to one. For example at ε≤1/(N+1) convexity already minimizes Z at zero. Taking N=2^(d−1) rules out transferring the conclusion from the full cube to arbitrary subsets.

## 4. An entropy bound uniform over cube sections

Let P consist of points in the unit d-cube with sum s. Write h for binary entropy in bits with h(0)=h(1)=0, H(x)=∑ h(xᵢ), c=s/d and J(x)=d h(c)−H(x). In this section J is the total deficit, not the per-site deficit in ROWSLICE. Consider the uniform probability on the vertices of P. Let V be their number. At most one coordinate of a vertex can be fractional by opposite perturbations of two fractional coordinates. Conversely any such point is a vertex by fixing the endpoint coordinates. The singleton cases d=1 or s in {0,d} are immediate. Otherwise let

    A = 4s(d−s),   B=d+1                           if s is integral,
    A = 24d(d−1) max(1,m(d−1−m)),    B=3d(d+1)    if m=floor(s)<s.

**Proposition 3.** Uniformly in x in P,

    2^(−J(x))/A ≤ α(x) ≤ B 2^(−J(x)).

### Integer sums

Put k=s. The following coefficient bound is convenient. Given positive wᵢ, let Eₖ be the sum of all products over k-element sets. For x in P,

    Eₖ / binom(d,k) ≥ 2^(−J(x)) ∏ wᵢ^xᵢ.

For completeness, choose z>0 so the independent Bernoulli probabilities zwᵢ/(1+zwᵢ) have sum k. Their sum is k with probability Eₖ z^k / ∏(1+zwᵢ). This probability is at least binom(d,k) 2^(−d h(k/d)). Here is an elementary extremal argument related to [Hoeffding's result on non-identical trials](https://doi.org/10.1214/aoms/1177728178).

Minimize the probability over all d-tuples of probabilities with sum k. Choose a minimizer with as few interior entries as possible. For any two interior entries, with their sum fixed, the objective is affine in their product by symmetry and multiaffinity. Unless the two are equal one can lower the objective, or move to an endpoint at equal objective. Hence all interior entries agree. The law is therefore a shifted binomial, evaluated at its integer mean. Adding a trial while keeping the number of successes at the mean fixed only decreases this binomial mass at the mean. Indeed for size n and integer mean j with 0<j<n, the ratio of new to old is

    (1+1/(n−j))^(n−j) / (1+1/n)^n < 1.

By complementation it also decreases when the mean increases by one with size. Reinsert all deterministic trials this way to obtain the lower bound. In the absence of interior entries the original probability is one. Finally each factor 1+zwᵢ is at least 2^h(xᵢ) (zwᵢ)^xᵢ by weighted AM–GM. Cancel z^k. This proves the coefficient inequality. Taking weights wᵢ=exp(b vᵢ) proves the lower depth estimate by Proposition 1.

### Nonintegral sums

Let s=m+δ with 0<δ<1. For a cut through x, sort the scores from greatest to least and consider coordinate j=m+1. Move xⱼ to δ without decreasing the score. If xⱼ<δ, take the deficit from lower coordinates. Their mass is at least δ−xⱼ since the first m coordinates contain at most m. If xⱼ>δ, transfer the excess to the first m coordinates, which have enough unused room. The remaining d−1 coordinates give y of sum m. The entropy of y is at least H(x)−1−log₂(3(d−1)). One bit pays for coordinate j. The others changed by total absolute amount at most one, so their total entropy loss is at most log₂(e(d−1)). This follows from |h(a)−h(b)|≤h(|a−b|) by binary coupling, and concavity when d−1≥2. For one remaining coordinate the bound follows from loss at most one.

By concavity (d−1)h(m/(d−1))≤d h(c). Apply the integer estimate on that smaller section, where a singleton needs no loss, then pay a factor d for specifying the fractional site. This gives the stated A. No ordering of the coordinates of x is assumed independently of the score.

### An upper bound that also tests fractional generators

For interior coordinates put Lₓ(y)=∏ xᵢ^yᵢ (1−xᵢ)^(1−yᵢ). It is convex and its logarithm is affine. The closed halfspace Lₓ(y)≥Lₓ(x) has threshold 2^(−H(x)). Its probability under uniform section vertices is at most B 2^(−J(x)). Indeed the mean of Lₓ over binary points of weight k is at most 1/binom(d,k) by summing product probabilities. Use k=s when s is integral, otherwise write the uniformly random vertex as the mixture of its two roundings with weights 1−δ and δ. Each rounding is uniform at its own weight. Convexity bounds the mean by the larger reciprocal binomial coefficient. For k=floor(s) or ceil(s), binom(d,k)≥2^(d h(k/d))/(d+1), and d |h(c)−h(k/d)|≤log₂(3d), with zero loss at integer s.

With boundary entries replace the probabilities xᵢ in the product by interior approximations, keeping x as the point defining the threshold, then take limits of upper bounds. There is no need to exchange a discontinuous halfspace indicator with a limit. An equivalent exact test fixes the endpoint coordinates by arbitrarily large finite penalties on deviations on any specified finite set. The same upper estimate holds if the vertex law is replaced by a uniform permutation of any one y in P, by convexity and averaging its decomposition into vertices. This proves Proposition 3 and the stronger permutation assertion.

## 5. A whole high-entropy region at the price of one orbit

For any x in P let N be the minimum number of points in P whose convex hull contains every permutation of x. Let M be the corresponding minimum for all points of P with entropy at least H(x). Then

    2^J(x) / B ≤ N ≤ M ≤ ceil(A 2^J(x) ((d+1) ceil(log₂(V+1))+1)).

To see the lower bound, test a uniformly permuted x. A convex representation requires some generating point on the high side of the permuted likelihood cut. A fixed generator has this property with probability at most B 2^(−J(x)) by the permutation assertion. Apply a union bound, or first do this with interior approximations to the probabilities and then pass to the limit.

For the upper bound draw the indicated number of independent uniform vertices. Each closed halfspace containing any point of the region has vertex mass at least 2^(−J(x))/A. There are at most (V+1)^(d+1) possible traces on the vertex set by hyperplane insertion in parameter space, as in [ROWSLICE §5.2](ROWSLICE_PROOF.md). The union bound on empty traces is strictly below one. If an eligible point were missed by the hull, strict separation would supply such an empty trace. Since V≤d 2^d the logarithmic overhead is O(log d), uniform over sums and coordinates. A single hull works, even for the continuum of eligible targets.

Taking two levels gives the exact ROWSLICE exponent with uniform additive logarithmic overhead for exact containment. This does not by itself prove the near-optimum converse for the original read problem. The stability step there is still needed. The stronger aligned-parameter estimates remain separate. All comparisons here are mathematical. No claim of access to an optimal read, or of efficiency for selecting a row, follows.
