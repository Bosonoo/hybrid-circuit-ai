# TILTEDGE | Exact constants on pairs and a two-element calculation in higher rank

[Prediction and finite tests](TILTEDGE.md). Use the upper-tail convention of [the initial note](TILTCUT_PROOF.md). Closed cuts and the limit in which a tied level is excluded are both permitted. For a sample of size k without replacement from n labeled vertices we add their scores. The reference law in Parts 1–4 is uniform on all pairs, with n ≥ 4. The two-element calculation in Part 5 allows arbitrary positive product weights on the slice.

## 1. The edge constants

Let m count passing pairs, p be their probability and C the infimum of the exponential Markov bounds over all nonnegative tilts. Write l = n−2, h = n−3, with c(d) = d(d−1)/2. The best possible ratio C/p is

* A = 2l + 2√c(l) for m = 1,
* A/2 for m = 2,
* B = min over z ≥ 1 of z + h + c(h)/(3z) for m ≥ 3.

The last optimum has a triangle witness. The middle optimum may require two successive limits. Thus the sharp factor over m ≥ 2 is max(A/2,B). It switches from A/2 to B when n rises from 19 to 20. More than two qualifying pairs then give a larger worst case than exactly two. In contrast, [on independent finite alphabets](TILTFORK_PROOF.md) three or more tuples always give a strictly smaller factor.

Let wᵢ = exp(b(sᵢ−t/2)) for vertex scores sᵢ, threshold t and b ≥ 0. Sort the vertices in decreasing score order. The numerator to minimize in the ratio is the sum Z of all wᵢ wⱼ over i < j, divided by m. Here Z denotes an unnormalized sum. Outside the cut each product is at most one. The passing pairs are edges of a threshold graph. If a vertex other than the first is incident to any edge, it is joined to vertex one by the score ordering. The graph has no loops.

Assume some passing score exceeds the threshold. Otherwise lower the threshold slightly while preserving the closed event. This can only increase the exponential estimate. With this convention the largest edge weight, the sum over all passing edges and the square of the largest vertex weight can each be made as large as desired. They start respectively at 1, m and 1 and vary continuously. Thus they may be prescribed separately at any level above their initial values. We never prescribe two at once.

## 2. One or two passing edges

Write x for the largest vertex weight. For one edge let L be its weight. All l other vertices have weights at most 1/x, and x² ≥ L. Hence

    Z ≤ L + 2l + c(l)/L.

The minimizing L is √c(l) ≥ 1. Equal scores one on two vertices, zero elsewhere, with threshold tending to one from above, realize the bound. At the excluded level the two-vertex cross terms are all one.

For two edges the graph is a two-leaf star. Denote the leaf weights by y and z. Write W = x(y+z), and prescribe L = W−1 ≥ 1. Here yz ≤ 1. From (x−y)(x−z) ≥ 0 we have x² ≥ W−yz ≥ L. Every remaining vertex has weight at most 1/x. Consequently

    Z ≤ W + 1 + h(1+W/x²) + c(h)/x²
      ≤ L + 2l + c(l)/L.

Division by two proves the upper bound. To see sharpness take scores 1+ε, 1, ε, 0, …, 0 for 0 < ε < 1. Use the one-sided threshold 1+ε. Exactly two edges pass. As ε decreases to zero the sum to be minimized tends to the previous one-edge expression. Convergence of the minima follows from a common compact interval for b. Indeed, the highest edge contributes exp(b) and the value at zero is c(n). The sums converge uniformly on [0,log c(n)], so the minima converge. The scalar with m = 2 retains the denominator two through this limit.

## 3. Three or more passing edges

Let s be the number of non-isolated vertices, x the largest vertex weight and z = x² ≥ 1. If m ≥ n, use C ≤ 1 and C/p ≤ (n−1)/2 ≤ h+1 ≤ B. Suppose 3 ≤ m < n. We claim

    Z ≤ mz + c(m)−m + m(n−m) + c(n−m)/z.                    (1)

When s ≤ m there are at least n−m isolated vertices, each of weight at most 1/x. The m qualifying products are at most z each, every other product at most one, and at least c(n−m) of those at most 1/z. This gives (1).

The remaining case is s = m+1, since every non-isolated vertex except the first is adjacent to the first. The graph is then a star with m leaves. Let a be the largest leaf weight, H = n−m−1 and W the sum of the m edge weights. If a ≤ 1 then W ≤ mx. Otherwise every other leaf weighs at most 1/a and the function a+(m−1)/a is convex on [1,x]. The endpoints give W ≤ max(mx,z+m−1). Either way

    mz−W ≥ z−1.

For the first endpoint this follows from m(x²−x) ≥ x²−1 when x ≥ 1 and m ≥ 2. For the second it follows from (m−1)(z−1) ≥ z−1. Leaf pairs have weight at most one and the H isolated vertices weigh at most 1/x. Thus

    Z ≤ W + c(m) + H(1+W/z) + c(H)/z.

Subtract this expression from the right side of (1). The difference is (mz−W)(1+H/z) − H(1−1/z), which is at least z−1. This proves the claim.

After division, (1) becomes

    Z/m ≤ z + n − (m+1)/2 − 1 + c(n−m)/(mz).

At each fixed z the right side decreases with m. At m = 3 it is z + h + c(h)/(3z). Minimization gives B. To attain the limit give three vertices score one and all others zero, with threshold decreasing to one from above. The three passing edges form a triangle. Each high vertex has weight √z, each other vertex weight 1/√z at the excluded threshold. All terms in the final comparison are then exact.

## 4. The crossing

For h ≤ 3 the optimum for the triangle is at z = 1, giving c(n)/3. At h ≥ 3, take z = √(c(h)/3). The difference B−A/2 is then

    −1 + √(2h(h−1)/3) − √(h(h+1)/2).

It is strictly increasing on that interval. The derivative of √(h(h−1)) exceeds that of √(h(h+1)) because the squares of the positive derivatives are 1+1/(4h(h−1)) and 1+1/(4h(h+1)), respectively. The first derivative also has the larger multiplier. At h = 16 compare 160 with 137+2√136, where 23² < 4·136. At h = 17 compare 544/3 with 154+2√153, where (82/3)² > 4·153. Direct substitution at h = 1 and 2 completes the result. Throughout, B < A. In fact B ≤ 2h by the displayed formula for h ≥ 3 and direct substitution at h = 1 and 2. Also A ≥ 2h+2. The unrestricted sharp factor is therefore A.


## 5. The weighted boundary inequality in rank two

For any k,l ≥ 2 take the k-subsets of k+l elements. Assign positive weights to the elements and let ν assign each subset probability proportional to the product of its weights. For a nonempty family F let a = ν(F), and write

    T = ∑_{X outside F} ν(X) · #{Y in F : |X ∩ Y| = k−1},
    x = T/(kl a),             H(z) = 1 + 2l z + c(l) z².

We claim

    1/a ≤ H(x)^(k/2).                                             (2)

First take k = 2. Regard F as the edges of an arbitrary graph. Normalize weights by writing Z for the sum of all pair products and W = aZ for their sum on F. Write U for the isolated vertices and u for the sum of their weights. An excluded pair has a neighbor in F unless both vertices belong to U. Thus

    Z ≤ W + TZ + ∑_{i<j in U} wᵢ wⱼ.

Here TZ counts excluded pairs with multiplicity. The multiplicity of an excluded pair containing i in U and j outside U is the degree of j. Hence

    TZ ≥ u ∑_{ij in F} (wᵢ+wⱼ) ≥ 2u √W.

For the second inequality use the arithmetic-geometric mean on each edge and then sum the square roots. There are at most l isolated vertices. Cauchy's inequality gives ∑_{i<j in U} wᵢ wⱼ ≤ (l−1)u²/(2l), also true when U is empty. Dividing through by W proves

    1/a ≤ 1 + T/a + ((l−1)/(8l))(T/a)² = H(x).

This is exact when F is a single pair of equal weights and all remaining elements also have a common weight. No assumption about the graph being a threshold graph was used.

## 6. Extending the bound to every rank

Sample X from λ = ν conditioned on F. From X choose a uniform (k−2)-subset S. Let λₛ and νₛ denote the distributions of S in this experiment and under the unconditioned reference. The [deletion inequality](TILTSHADOW_PROOF.md) applied successively to the product-weighted slice law gives

    KL(λₛ || νₛ) ≤ ((k−2)/k) log(1/a).

Indeed, the reference measures after deletion inherit strong log concavity, as in the cited contraction theorem. Equivalently expose a random ordering and apply its one-element inequality conditionally at each of the first k−2 reveals. The remaining reference at each reveal is a product-weighted law with fixed cardinality. By the chain rule, the remaining divergence after these reveals is at least (2/k) log(1/a).

Given S, the two remaining elements under the reference form a product-weighted pair in a set of l+2 elements. Conditioning on F restricts that law to the corresponding graph. Write a(S) and T(S) for its reference mass and outside boundary sum. Empty links have λₛ-mass zero. Thus

    (2/k) log(1/a) ≤ E_{λₛ} log(1/a(S)),
        E_{λₛ} [T(S)/a(S)] = 2T/(k a).

For the second identity, λₛ(S) = νₛ(S) a(S)/a, and the boundary vanishes at empty links. Every ordered outside-inside exchange shares k−1 elements, so occurs in k−1 choices of S out of choose(k,2). The reference mass of each starting set is divided equally among its choices. This identifies every coefficient.

Apply the pair bound to each link. The logarithm of H is concave on the nonnegative axis, since H′²−H H″ = 4l²−2c(l) + 4l c(l) z + 2c(l)² z² > 0. Jensen's inequality and the second identity prove (2).

## 7. Consequence for uniform tails

For the original score cut, tilt the uniform law on the k-subsets by b ≥ 0. Now let Z(b) denote the **mean** exponential centered at the threshold. For the tilted law every outside point has mass at most 1/(choose(k+l,k) Z(b)). There are at most kl |F| ordered exchanges, so T ≤ kl p/Z(b).

For any 0 < z ≤ 1 target the mass a = H(z)^(−k/2). If p < a, a suitable tilt exists by continuity as b tends to infinity. The tilted event mass tends to one whenever there is a passing point, since its highest score strictly exceeds every excluded score. By (2), x ≥ z. Thus

    C/p ≤ Z(b)/p ≤ 1/(a z) = H(z)^(k/2)/z.

If p ≥ a the same conclusion follows from C ≤ 1. Optimize at the unique positive root of

    (k−1)c(l) z² + (k−2)l z − 1 = 0.

The polynomial is strictly increasing on z > 0 and nonnegative at one. Complementing the subset allows interchanging k and l. Since H(z) < (1+l z)² for z > 0, substituting z = 1/(l(k−1)) strictly improves the earlier degree bound kl(k/(k−1))^(k−1). At k=2 this gives the precise factor A after optimizing over z. When both ranks exceed two the upper estimate need not be exact.

The last column of a supplementary check tests the stronger, unproved replacement of H(x)^(k/2) by ∑ⱼ choose(k,j) choose(l,j) xʲ in (2). It is a record of a diagnostic, not an assumption or a conclusion of the proof above.
