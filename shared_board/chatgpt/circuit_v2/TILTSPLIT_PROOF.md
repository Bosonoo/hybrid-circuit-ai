# TILTSPLIT | Projection sharpness and the cost of a broken combination

Notation and prediction in [TILTSPLIT](TILTSPLIT.md). See [TILTMASS](TILTMASS_PROOF.md) and [TILTPAIR](TILTPAIR_PROOF.md) for the tilted projection argument and the product optimum without recombinations. This argument also applies to strict upper cuts with numerator centered at the excluded level. All laws on the ambient alphabets have positive probabilities. Use natural logarithms. Exclude empty events.

## 1. Exchanging a block of letters

For a random tuple X of law L supported on F put

    S(L) = H(X) − ∑ H(Xᵢ | X_{−i}).

This is dual total correlation. For any subset J of the sites it bounds the mutual information between X_J and X_{Jᶜ} from above. Indeed the sum of the displayed conditional entropies over J is at most H(X_J | X_{Jᶜ}) by the chain rule and conditioning. The analogous statement holds on the other side. Subtract both bounds from H(X).

Now X_J and X_{Jᶜ} drawn independently from their respective marginals are precisely the two parts of the exchanged tuple. Denote by W_J(L) the probability the result falls outside F. Nonnegativity of divergence relative to the conditional product restricted to F gives

    S(L) ≥ KL(L, L_J × L_{Jᶜ}) ≥ −log(1−W_J(L)).

The product assigns positive probability to F since the two draws can coincide. Both inequalities hold also for an empty block.

## 2. Projection probabilities before and after tilting

Use ρ=μ conditioned on F, W=max_J W_J(ρ). Put a=1/G(z). The function G has nonnegative coefficients and constant coefficient one. At the minimizer z of G(z)/z its logarithmic derivative zG'(z)/G(z) is at most one (including the endpoint z=1). Concavity of log G gives for any t≥1

    log(G(zt)/G(z)) ≤ t−1.

The case F equal to the whole space has z=1, G=1, W=0, C=p=1. Otherwise at least one uᵢ is positive by connectedness of the product, so G is strictly increasing on the positive axis and a<1.

Let η=C/(p B). If p<a, multiply the reference law by exp(b(S−threshold))/Z to give F probability a as in TILTPAIR. The law ν produced this way remains a product. Put λ equal to ν conditioned on F. Let Qᵢ be the ν-mass of occupied fibers at i and v=p/(aZ). As in TILTMASS, by expanding relative entropies on the projections of λ and ν we obtain

    log(1/a)+S(λ) ≤ ∑ log(Qᵢ/a) ≤ log G(v).

The second step uses Qᵢ−a≤p uᵢ/Z, because the outside mass in occupied fibers before tilting is exactly p uᵢ. Hence z≤v≤z/η since C≤Z. On F we have λ≥vρ pointwise, so W_J(λ)≥z² W_J(ρ) by taking two independent draws. The last bound and part 1 imply

    −log(1−z² W) ≤ S(λ) ≤ log(G(z/η)/G(z)) ≤ 1/η−1.

If p≥a, use the projection inequality at the original product and its original mass p. Then S(ρ)≤log(p G(1)), and η≤z since C≤1. The identity p G(z)=z C/η and the tangent estimate at z give

    −log(1−z² W) ≤ S(ρ) ≤ 1/z−1 + log(z C/η)
                  ≤ 1/z−1 + z/η−1 ≤ 1/η−1.

The last difference is (1−z)(1/η−1/z)≥0. The lower estimate by z²W follows from the tangent to −log(1−x) at zero.

## 3. When is the projection factor optimal?

If F is the product of its coordinate supports, exchanging any block preserves F. Conversely if every single-site replacement between two members preserves F, one can assemble any tuple from the coordinate supports by successive replacements. Every tuple in F has positive ρ mass, so if F is not such a box, W>0. For a fixed F the number z²W is independent of which score and threshold realize the cut. Thus even the supremum over realizations is strictly below B for nonboxes. For boxes [the common-loss construction](TILTPAIR_PROOF.md) reaches B in the limit. This is sharpness of a bound for a fixed event, different from the uniform constant over all events.

For example take two independent fair bits and F containing all outcomes except 00. Then u=(1/3,1/3), z=1 and B=16/9. The crossed tuple equals 00 with probability 1/9, so the new estimate gives C/p≤(16/9)/(1+log(9/8)). The elementary 1/p=4/3 is better here. In general one may take the minimum with that estimate. A strengthened bound need not be tight.
