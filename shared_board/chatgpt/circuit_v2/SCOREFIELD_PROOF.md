# SCOREFIELD | A sector certificate for the nearest win against every rival

[Analysis plan](SCOREFIELD.md) in [Archive 363](https://github.com/Bosonoo/hybrid-circuit-ai/commit/6f58aa8668e5e1ccf5148f96e3134496a955ed74). Earlier inputs are [integer contractions](SCOREHULL_CHECKS.md) and [the relaxed problem with four rivals](SCOREANGLE_PROOF.md). Retain each of the 179 archived impossible references and the same target. The new comparison uses all 22 competing classes. This is a diagnostic optimization over *all possible* terminal vectors. No such optimization operates in the tested model.

## What is minimized

Let B be the 22 target-minus-rival readout rows. H contains the three pre-normalization responses as columns and h is the joint response. K denotes the closed polyhedral cone {y : By ≥ 0}. The earlier check found Bh strictly positive and H of full column rank. For every nonzero y in K, y + εh has a strict win for every ε > 0 and tends to y. So the infimum of the squared fraction of length outside the column space S of H among strict wins equals its minimum over unit vectors of K. A tie at the closest direction can thus certify an infimum without being counted as a strict prediction.

For fixed unit x in S, the nearest point on a ray with unit direction y in K has distance squared 1 − max(0, xᵀy)². Minimize over both x and y. First optimizing x for fixed y replaces the squared inner product by ‖P_S y‖². The sign is unrestricted in S. Optimizing y and the ray scale for each x instead gives

    τ_all = min_{c ≠ 0} distance(Hc, K)² / (cᵀGc),     G = HᵀH.

This conversion avoids a search over the 32-dimensional space of terminal vectors. Put A = BH and M = BBᵀ. G and A come from the existing data. Compute M by polarization from the anonymous squared output-row distances, M_ij = (d(target,i) + d(target,j) − d(i,j))/2. The extraction uses the original common dyadic scaling and checks the earlier parent hashes. Compare the submatrix at each group of four earlier rivals with the original contraction, and check the joint Gram matrix by exact integer pivots. The algorithm below requires nonsingular M. A singular matrix retains the earlier bounds with an explicit flag.

## Lower certificate

For any q ≥ 0 and y in K, completing the square in ‖y − Hc‖² and using qᵀBy ≥ 0 gives

    distance(Hc, K)² ≥ −2 qᵀAc − qᵀM q.

At a sampled ray choose q with s = Mq + Ac ≥ 0 and qᵀs = 0. The point Hc + Bᵀq then attains equality because it is feasible, its squared displacement is qᵀMq and qᵀAc = −qᵀMq. Thus one ray gives an upper bound on the global minimum. The positive denominator cᵀGc is computed exactly.

For a cone with independent rays v₁, v₂, v₃, take nonnegative coefficients w_j and set c = Σ w_j v_j, q = Σ w_j q_j. Each q_j is the nonnegative witness for its ray. The interpolation need not be optimal in the interior. To certify t as a lower bound over the entire sector, it suffices that the symmetric matrix

    F_ij(t) = −q_iᵀ A v_j − q_jᵀ A v_i − q_iᵀ M q_j − t v_iᵀ G v_j

is copositive. Indeed, wᵀF(t)w is the lower certificate minus t cᵀGc. A positive rescaling of a ray and its witness effects only a positive diagonal congruence. This permits primitive integer directions and independent clearing of denominators at each vertex.

## Constructing the interval

[The solver](scorefield_math.py) starts with all eight closed octants in coefficient space. Each is specified by three signed axes with fixed powers of two chosen using the diagonal of G. Subdivide a triangle by its three edge midpoints into four triangles. Its positive hull is the union of the four new positive hulls. Child vertices are multiplied by two together, maintaining the affine section within each parent. Drop no boundary.

At a vertex try block changes to the support of q. On a fixed support I solve M_II q_I = −A_I c by fraction-free elimination. A repeated active set or 48 unsuccessful steps invokes a one-coordinate active-set calculation with a 4,096-iteration safety limit. Independently re-evaluate all inequalities and complementarity before accepting any vertex. A failure of a solver is not a valid certificate.

For each sector compute a sufficient lower bound where all entries of F are nonnegative. The inequalities with positive, zero and negative Gram entries are handled separately. If no such nonnegative grid point is found, use zero from nonnegativity of squared length. Take the minimum over leaves for the global lower bound. The best upper bound is the smallest value at any explored vertex, rounded up. Refine a leaf with lowest lower bound first, breaking ties by the integer address. Visit siblings and roots in the opposite order on replay. The grid unit is 10⁻¹³. Seek width at most 999 units, tighter than the 0.000001 reporting criterion. Stop at 2,048 splits per question and retain any wider enclosure. Intersect with the four-rival lower bound and D(h). There is no retuning on measured cases.

## Verification by an independent stopping test

[The verifier](scorefield_verify.py) reuses vertex proposals. It checks them by direct contractions, verifies the reported upper ray and starts a separate depth-first search at the single global lower threshold. It never needs the original priority heap. If a leaf had an entrywise certificate at t′ ≥ t, its matrix at t adds a positive semidefinite Gram term to the matrix at t′. In particular the new matrix is copositive, even if some off-diagonal entries are negative. Zero needs no search. The first verifier demanded a dual interpolation even for a zero lower bound in the synthetic zero-budget test. That test failed, the nonnegativity case was made explicit, and all eight synthetic tests passed before examining real contraction angles.

For each triangle test copositivity exactly. By homogeneity minimize wᵀF(t)w on w ≥ 0, Σ w_j = 1. Check the three vertices and three edges. A symmetric two-coordinate restriction passes when both diagonal entries are nonnegative and either its off-diagonal is nonnegative or the diagonal product is at least the square of the off-diagonal. An unobserved negative minimum in the relative interior must have a positive definite tangential Hessian. Otherwise a descending direction contradicts minimality, or a flat direction takes the same negative minimum to the boundary. When definite, solve the two stationary equations by determinants and check the value if the solution is interior. This exact check may stop sooner than the construction. It must cover all eight octants with no more splits. An unresolved leaf at the cap is an error of verification.

## Running the check

Use isolated CPython 3.13.14 with assertions on, one numerical thread and 17 GiB free. From the public directory, the tests and three analysis commands need only the standard library. E denotes elapsed seconds of this analysis through the prior command rounded up.

```text
python -I -B test_scorefield.py
python -I -B scorefield.py --elapsed E1
python -I -B scorefield.py --reverse --elapsed E2
python -I -B scorefield_verify.py --elapsed E3
```

To reconstruct class distances as well, first obtain only the nine trusted synthetic parents from [SPLITINK](SPLITINK_CHECKS.md). Insert the two CPU PyTorch commands below before the analysis and include their cost in the same clock. Do not load untrusted checkpoints.

```text
python -I -B scorefield_extract.py PARENTS --elapsed E
python -I -B scorefield_extract.py PARENTS --reverse --elapsed E
```

The **edges** file stores the 253 pairwise squared distances for each parent. In **individual**, lower and upper are integer grid coordinates before intersection. The three signed upper-ray coefficients are a, b, c. The columns splits and vertices describe the forward solver. The met bit refers to the tighter search criterion. The wide bit marks a final interval wider than the reporting criterion. Exact fraction endpoints give τ_all, τ_all/D(h) and τ_all divided by the four-rival infimum. In **summary**, sample sizes count references, not independent fits. A count with denominator k tests τ_all > 1/k. Include strict, at most and unresolved separately. A lower endpoint equal to a boundary does not imply a strict inequality. Minima, ordinary medians and maxima are enclosed by applying the same monotone statistic separately to each list of endpoints. Empty samples remain NA.

## Antecedents

The tools include projection onto polyhedral cones, nonnegative least squares, simplicial partition and copositivity. See [Lawson and Hanson](https://doi.org/10.1137/1.9781611971217), [Portugal, Júdice and Vicente](https://doi.org/10.1090/S0025-5718-1994-1250776-4) and [Bundfuss and Dür](https://doi.org/10.1016/j.laa.2007.09.035), with the cone-angle literature in the [four-row analysis](SCOREANGLE_PROOF.md). Our use is the construction and verification of an all-class readout bound from observed joint and separate interventions. We do not claim to have introduced those optimization methods.
