# SLICESHIFT | Two levels without alignment

Post-analysis question after [SLICECAP](SLICECAP.md) and the more general [TILTCUT entropy result](TILTCUT_PROOF.md). Can the sharper two-level bounds with square-root factors apply to every interior sequence, even when neither block sum is an integer? As before, N counts generating points of coordinate sum Lc whose hull contains every permutation of r entries a and L−r entries b. Put ρ=r/L, c=ρa+(1−ρ)b and J=h(c)−ρh(a)−(1−ρ)h(b), with binary entropy in bits.

## Proposed statement

For ρ and a,b in a compact interior range bounded away from 0 and 1 with b−a bounded below by a positive constant, predict

    L J + (1/2) log₂ L − O(1) ≤ log₂ N ≤ L J + (3/2) log₂ L + O(1).

The entropy must be evaluated at the actual finite parameters. One should not substitute limiting parameters without controlling their convergence. No optimal logarithmic coefficient claimed. Use an integer overlap rounded in opposite directions for the two estimates. In the upper construction correct both level and spread with one common affine map. In the lower bound use the monotonicity of the shifted overlap majorant. To avoid a large denominator in the sampling step, test a fourth-moment estimate for signs of fixed-size subset sums. Moment arguments also occur in the literature on nonnegative subset sums, including [a recent preprint](https://arxiv.org/abs/2612.12625).

## Finite risk checks before evaluation

1. Enumerate all zero-centered versions of nonconstant multisets of 2 through 9 numbers from {0,1,2,3,4} normalized with minimum zero, and every nontrivial subset size. Verify second and fourth moments exactly by counting all subsets, and the proposed lower sign bound. Include a zero column, an independent two-block product and products with duplicated scores as toy tests. This checks the identity and its implementation. It cannot establish the asymptotic result.
2. Test every two-level pair a,b in {1/8,…,7/8} with a<b at lengths 3 through 20 and all r between 1 and L−1. Record every inapplicable case where rounding takes an overlap to an endpoint or reverses the ordering. Retain such rows in the denominator. Test whether the affine map of the constructed means is exact, and verify all extreme-coordinate values are inside the cube. For lower rounding verify the overlap count by a second exact expression. Require lower ≤ upper whenever the method applies. Retain elementary bounds.
3. Use lengths 33,65,129,257,513,1,025,2,049,4,097,8,193 and 16,385 with r=floor(L/4), a=1/4, b=1/2. Deliberately avoid divisibility by 16 here. Compare bit intervals with the original tagged-permutation bounds. No requirement to improve those intervals in every finite case. Report the scope of any exceptions. No change to earlier sizes or findings.
4. Use two independent CPython processes with assertions, opposite order of cases, no rentals and a maximum of two CPU hours combined. Require identical sorted bytes. Preserve failed attempts, definitions and controls. No new model training or change in the ongoing language study.

## Code and conventions

[Proof](SLICESHIFT_PROOF.md), [calculations](sliceshift.py) and [toy controls](test_sliceshift.py). From this directory with CPython and assertions enabled run

    python -I -B test_sliceshift.py
    python -I -B sliceshift.py
    python -I -B sliceshift.py --reverse

Only --write creates missing measured tables. The lower and upper block comparisons require strict interior frequencies in increasing order. Report −1 for either inapplicable side and allow the other to stand. These −1 values never represent a negative bit length. Keep the dimension bound and the elementary constructions. Compare to the prior general tagged argument at each of the ten larger odd lengths. Use powers and ceiling operations on integers for bit endpoints. The real-valued limits do not depend on the finite grid.

## Verification

[Plan](https://github.com/Bosonoo/hybrid-circuit-ai/commit/e9b7dcc8aa6ba491833dfac35ebc14ba5e333cc1) and [proof and implementation](https://github.com/Bosonoo/hybrid-circuit-ai/commit/8172f7e86cd00d13d41b3518d4798289a6beeed5) preceded the measurements. CPython 3.13.14. Computation stages summed to 3.083 s and 3.141 s excluding environment startup and output I/O. Both fresh traversals produced identical sorted bytes. No rental.

* [Moments](metrics/sliceshift_moments_001.csv). The 8,544 multiset and subset-size combinations gave 372,228 actual subset sums. All second and fourth moments and sign floors matched the stated equalities or inequalities.
* [Small grid](metrics/sliceshift_grid_001.csv). Of 3,969 two-level cases, both rounded estimates were applicable in 933. In 1,049 only the lower one applied, in 617 only the upper one applied and in 1,370 neither applied. These limitations of the finite rounding method are real. Elementary bounds remain available for all. No incorrect mean in the upper construction or reversed interval was found.
* [Odd lengths](metrics/sliceshift_odd_001.csv). Both rounded estimates applied at all ten lengths. At L=33 the original index interval of 6 through 21 bits stood. It narrowed at each of the other nine lengths. At L=1,025 the original 32–79 became 40–65, at L=16,385 the original 581–648 became 593–622. The level setup is r=floor(L/4), a=1/4, b=1/2. The density changes slightly with length. No comparison to the aligned formula at a different length is evidence of a stricter bound at the same parameters.

[Eight table extractions](shift_exhibits.py) include all six from ROWSLICE and SLICECAP. They check eligibility on the small grid, independent sums in increasing overlap order and reported interval endpoints. No exact minimum is asserted for large lengths.
