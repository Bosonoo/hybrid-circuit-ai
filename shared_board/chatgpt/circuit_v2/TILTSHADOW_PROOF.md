# TILTSHADOW | Sharp comparison in products and a degree bound for bases

Proof supplement to [the verification plan](TILTSHADOW.md). The [earlier argument](TILTCUT_PROOF.md) tilted the uniform law to balance a cut. The entropy comparison below instead tilts to a specific mass between one quarter and one half, including the lower endpoint. It is the threshold's **exclusion** of the low neighbors that gives sharp examples.

## 1. Definitions and bound

Let Ω be the collection of bases of a matroid of rank k on a finite set. Let D be the largest number of neighbors obtainable from a single base by removing one element and inserting one other element. For a fixed linear score evaluated on incidence vectors and real threshold t define

    F={x in Ω : score(x)≥t},  p=|F|/|Ω|,
    Z(b)=mean exp(b(score(x)−t)),   C=inf Z(b) over b≥0,

where the mean is over uniform Ω. If k≥2 and D≥2 put

    R = D (k/(k−1))^(k−1).

Then p≤C≤Rp. For one base use R=1. For rank one use D+1 because every two different bases are adjacent. For D=1 the connected basis graph has just two vertices and two suffices. These small-support bounds follow from C≤1 whenever p>0. At p=0 take b to infinity. Complementation turns bases into dual bases and scores into a linear functional plus a constant. It preserves D, so the smaller of the two bounds is available. No independence of elements in a random basis is assumed.

### A consequence of a known contraction

Write ν for the law on Ω after tilting by b. The weight of a selected set is proportional to the product of its element weights. Write ν⁻ for its law after uniformly deleting one element. Let ∂F be the set of all (k−1)-subsets that can be obtained by one deletion from members of F. For a=ν(F)>0,

    ν⁻(∂F) ≥ a^((k−1)/k).                                  (1)

Indeed, condition ν on F. The relative entropy against ν is log(1/a). After deletion the conditioned law has support in ∂F, so its relative entropy against ν⁻ is at least log(1/ν⁻(∂F)). By contraction this latter relative entropy is at most (k−1)/k times the original. See [Cryan, Guo and Mousa](https://doi.org/10.1214/20-AOP1453), [preprint Lemmas 10 and 11](https://arxiv.org/abs/1903.06081). Basis generating polynomials have the required strong log-concavity, preserved by positive changes of variable. The contraction concerns deleting one uniformly chosen element, not the whole delete-and-resample chain.

An alternative derivation of this step uses the one-element argument of [Anari et al.](https://arxiv.org/abs/2106.04105). Let λ be any law on bases, and λ₁ and ν₁ their single-element marginals obtained by choosing one element uniformly. For rᵢ=λ₁(i)/ν₁(i) on nonloops, the normalized basis polynomial g of ν satisfies g(r)≤1. Its logarithm is concave and the tangent at the all-ones vector has slope vector kν₁, giving a zero upper bound on log g(r). Boundary values follow by continuity. By the entropy inequality,

    KL(λ || ν) ≥ E_λ[log ∏_{i in X} rᵢ] − log g(r)
               ≥ k KL(λ₁ || ν₁).

Reveal bases in uniform random order, which preserves the full divergence. The first observation uses at most 1/k of it. Conditioned on that observation the remaining reference distribution is a product-weighted law on the contracted matroid. By induction the last observation uses at least 1/(k−1) of the remaining divergence on average, with the rank-one case immediate. It therefore accounts for at least 1/k of the original divergence. Forgetting that last observation contracts as required. This is included to make the known ingredient and its conventions explicit.

### From (1) to a tail comparison

For any x outside F let c(x) be the number of elements of x whose deletion gives a member of ∂F. Each such opportunity can be assigned to one adjacent member of F. The removed element is determined by the ordered pair, so ∑_{x outside F} c(x) ≤ D |F|. A member of F reaches ∂F with certainty. Every x outside F has ν(x)≤1/(|Ω| Z(b)). Hence

    k(a^((k−1)/k)−a) ≤ k(ν⁻(∂F)−a)
                       = ∑_{x outside F} c(x) ν(x) ≤ Dp/Z(b).      (2)

The left side is maximized at a₀=((k−1)/k)^k with value ((k−1)/k)^(k−1). If 0<p<a₀ such a tilt exists, since ν(F) starts at p and tends continuously to one. Thus C≤Z(b)≤Rp. For p≥a₀, 1/p≤(k/(k−1))^k≤R by D≥2. This proves the claim.

## 2. Sharp finite factor on a product

Use k≥2 positions and m≥2 letters at every position. Select one letter at each position. The bases form a partition matroid with D=k(m−1). Each score is a sum of arbitrary site scores. The basis law is uniform before tilting. For products (1) also follows directly by the projection inequality. If Y is the tilted product input conditioned on F, the sum over sites i of the relative entropies of Y with site i omitted against the corresponding product marginals is at most (k−1) times the original divergence. To see this, expand each divergence by the chain rule in the same site order. Deleting a conditioning variable can only decrease expected divergence against a fixed single-site reference by convexity. Each contribution occurs k−1 times. The support lower bound on each projected divergence and arithmetic vs geometric mean give (1).

Fix one target tuple. Score one for each position matching it. Set t=k−1+ε for 0<ε<1. Only that tuple qualifies. For z=exp(b) the ratio Z(b)/p is

    z^(1−ε) (1+(m−1)/z)^k .

As ε decreases to zero this has limiting infimum over z≥1 at z=(k−1)(m−1), with value exactly R. For example, differentiate at positive ε to get the constrained minimizer max(1,(m−1)(k/(1−ε)−1)), which converges to that point. This example proves the best uniform factor as a supremum. A threshold exactly k−1 lets all neighbors in and gives a different event.

For the least closed halfspace mass α and the Cramér transform I as in [TILTCUT](TILTCUT_PROOF.md), the same factor relates α(y) and exp(−I(y)). The upper bound on their ratio follows by taking the infimum over directions. For sharpness choose the point y with match probability 1−(1−ε)/k and the other probabilities (1−ε)/(k(m−1)) at each site. The displayed score cut through y contains one vertex. No containing closed halfspace can contain fewer vertices, because y belongs to their convex hull. The minimizing tilt above has expectation y and hence minimizes the full exponential mean centered at y by convexity, even among all directions. Thus both ratios coincide in this example. This gives the sharp factor d(d/(d−1))^(d−1) in the d-dimensional binary cube for d≥2. The rank-one binary value is two.

The proof is for arbitrary additive site scores and for bases under the stated reference law. It does not assert an optimal factor for the uniform k-subset slice or arbitrary matroids separately. In particular different neighbors can yield the same deleted set. Such overlap allows slack in (2).
