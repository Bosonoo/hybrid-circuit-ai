# SCOREANGLE | A sharp bound using only the fixed rival set

[Plan](SCOREANGLE.md) at [Archive 359](https://github.com/Bosonoo/hybrid-circuit-ai/commit/0f9a235c3b0fb217112a155846ff2f02639c529c). The contractions are the public [SCOREHULL](SCOREHULL_CHECKS.md) files in [Archive 360](https://github.com/Bosonoo/hybrid-circuit-ai/commit/9fe83b47f1811a82b196c0d49d94f74525dcbcdd). This is an examiner calculation. No alternative state is actually fed into the model.

## The distinction

A state can travel far outside the span of three other states for reasons incidental to its winner. A projection along one witness vector measures such a displacement but does not give a uniform lower bound across all possible realizations of the same decision. A different state might have very small positive margins. Here is a uniform certificate. It requires only the same four rival directions, without choosing a more favourable subset. It applies also if each state and each contrast was scaled by a different positive factor before the Gram matrices were recorded.

## Proposition

Work in a real Euclidean space. Let H have d independent columns spanning S. Let B have d+1 rows. Suppose A = BH has rank d and Aᵀq = 0 for a strictly positive q. Assume a vector h exists with Bh strictly positive. Delete row i to obtain A_i and B_i. Write P for orthogonal projection onto S. For nonzero y put D(y) = ‖(I−P)y‖²/‖y‖². Then

    inf { D(y) : By > 0 }
        = min_i min { D(y) : B_i y = 0, ‖y‖ = 1 }
        = min_i λ_min(A_i (HᵀH)⁻¹ A_iᵀ, B_i B_iᵀ).

The two matrix arguments denote the smallest generalized eigenvalue of a symmetric definite pair. It is positive. The middle minimum is over entire kernels. No sign search over the remaining row is needed. With additional rivals the right hand side is only a lower bound. A necessary departure for one fixed terminal readout does not imply a need for a particular internal computation earlier in the model.

### Proof of the first identity

Every A_i is invertible because the only row dependence up to scale has no zero coefficients. The image of B contains the image of A and also Bh, whose inner product with q is positive, hence B has rank d+1. The ambient dimension is at least d+1. Every nonzero y with By nonnegative and B_i y = 0 can be approximated by strict realizations y + εh as ε decreases to zero through positive numbers. For any nonzero vector in the kernel of B_i, a possible change of sign makes the one remaining comparison nonnegative. D is unchanged by the sign change. This proves the upper bound by every individual kernel minimum.

For the converse take a strict y = Hc + t, with t orthogonal to S. It has t nonzero, because qᵀBy = qᵀBt is positive. Keep t fixed and vary c. The map c ↦ Ac + Bt is a bijection onto the hyperplane qᵀz = qᵀBt because the columns of A span the orthogonal complement of q. Its nonnegative part is a simplex with vertices z_i = (qᵀBt/q_i)e_i. The corresponding y_i have B_i y_i = 0 and share t. In these coordinates y is their convex combination with coefficients q_i(By)_i / (qᵀBt). The norm of y is at most the largest norm of these vertices. Its squared orthogonal fraction is at least the smallest vertex fraction. This gives the reverse inequality including the case where B itself has a nontrivial kernel.

### Proof of the spectral formula

For each i, maximize the inner product of a unit vector in S with a unit vector in ker B_i. Optimizing in either order gives both the maximal projected length from the kernel onto S and the maximal projected length from S onto the kernel. Subtract their common square from one. On the kernel side this gives precisely the minimum D. On the S side it gives the minimum squared projection onto the row space of B_i. For vectors Hc this is the least generalized eigenvalue of

    A_iᵀ (B_i B_iᵀ)⁻¹ A_i  against  HᵀH.

Interchanging a square matrix and its transpose preserves its singular values. Apply that observation to the matrix obtained by whitening A_i on the left by B_i B_iᵀ and on the right by HᵀH. Both whitening matrices use inverse square roots. This yields the stated form. All d singular values are positive. No whitening is required in the numerical certificate.

### A check by hand

Set d = 3 in four coordinates. S consists of vectors with last coordinate zero. Write y = (x, t). Require each x_j + t > 0 and also t − sum(x) > 0. The sum of the four inequalities gives 4t > 0. Set t to one by rescaling. The closed section has one vertex (−1,−1,−1) and three permutations of (3,−1,−1). Their largest squared length in S is 11, giving infimum 1/12. The successful point (0,0,0,1) has D = 1. This illustrates why replacing the infimum with a measured displacement can exaggerate how much out-of-span energy was necessary.

## Reproduction

From the V2 directory with the earlier score files available and optimization disabled, run

```text
python -I -B test_scoreangle.py
python -I -B scoreangle.py --elapsed E1
python -I -B scoreangle.py --reverse --elapsed E2
python -I -B scoreangle_verify.py --elapsed E3
```

Use cumulative elapsed seconds rounded upward in E1 through E3. All programs use only Python's standard library. Keep one CPU thread, no rental and at least 17 GiB free. Reproduce the earlier [SCOREHULL](scorehull.py) results independently to check the population and certify the Gram matrices, support signs and strictly positive reference outputs.

[Construction](scoreangle.py) clears denominators using the integer adjugate. For each deleted row, test whether the first matrix in the proposition minus a candidate scalar times the second is positive semidefinite. This is equivalent to the scalar being no larger than the least eigenvalue. All principal minors suffice. Check singularity separately for an exact boundary. [Verification](scoreangle_verify.py) solves the **transposed** form by rational elimination, then tests definiteness through the coefficients of det(λI + M). For a real symmetric M these coefficients are all nonnegative precisely when no eigenvalue is negative. Negative eigenvalues give positive roots, and the reverse implication follows by expanding the product for nonnegative eigenvalues. The verifier checks brackets without repeating bisection. The group summaries share code.

The face file stores endpoints in units of 2⁻⁹⁶ for each deletion and for their minimum. Mask bit i marks a face that could attain the minimum at that precision. An unresolved mask is not a proof of equality. Scores vs100, vs1000 and vs10000 are signed comparisons of the minimum with the **reciprocal** of the indicated integer, computed exactly. The summary file includes all 54 groups and six pooled records. Endpoints for the minimum, median and maximum of τ and τ/D use the same ordered operation on the respective lists of endpoints. If the sample is empty, NA is explicit. Questions on one table are dependent observations. A higher count above a threshold does not imply success on new data.

## Relation to earlier methods

Angle calculations for linear subspaces and cones, condition numbers for conic feasibility and reduction to eigenvalue problems have a substantial history. See [Amelunxen and Bürgisser](https://doi.org/10.1137/110835177), [Seeger and Sossa](https://doi.org/10.1007/s11750-015-0382-z), [de Oliveira, Sessa and Sossa](https://doi.org/10.1007/s10957-024-02424-3) and [Antezana and Corach](https://doi.org/10.1016/j.laa.2008.08.001). The proposition exploits the specific positive full-support obstruction, reducing this diagnostic to exactly d+1 row deletions. It does not rely on a claim of novelty for the general cone angle, or on pointedness of the cone of successful states.
