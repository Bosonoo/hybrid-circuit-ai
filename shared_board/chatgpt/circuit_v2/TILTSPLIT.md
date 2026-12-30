# TILTSPLIT | How much can a nonrectangular cut lose?

Proof-driven extension of [TILTPAIR](TILTPAIR.md). This study was developed after seeing all fourteen sets of product results A–N. They remain exploratory evidence. We consider the mass of incompatible recombinations of qualifying tuples. The assertion is about an optimization over all additive scores exposing the same event. No learned memory or neural behavior is inferred.

## Prediction

Use C,p and the finite product setting of [TILTMASS](TILTMASS_PROOF.md). For a nonempty upper cut F with positive probability p under the product μ put ρ=μ conditioned on F. For each split J of the sites from their complement, form a candidate from sites J in an independent ρ draw and the remaining sites of a second draw. Let W be the largest probability over all splits that the candidate falls outside F, counting all ordered pairs with their true weights. Full and empty splits, both with probability of failure zero, are allowed.

As in [the previous refinement](TILTPAIR_PROOF.md) let uᵢ be the μ-probability of the occupied fibers at i divided by p, minus one. Put G(z)=∏(1+uᵢz), let z minimize G(z)/z over 0<z≤1, and put B=G(z)/z. I predict that

    Bp/C − 1 ≥ −log(1−z² W) ≥ z² W.

Natural logarithms. This applies also to the limiting exponential comparison on strict cuts. It predicts a strict, quantitatively uniform gap below B for every fixed nonrectangular event. Conversely, for a rectangle B is already known to be optimal over all additive scores presenting that rectangle. The best individual score on a rectangle can still require a one-sided limit.

## Checks fixed before adding recombination measurements

* Use the same A–N assignments and cut levels. Keep all old scores, multiplicities, singleton, one-site and endpoint cases. Compute W over all partitions into a block and its complement by counting rejections in products of their conditional marginal weights. For the best single-coordinate probability also compute the result by enumerating missing completions within fibers. Use independent ordered-pair checks on small cases. Verify W=0 exactly for boxes.
* Further checks O, P, Q use site weights respectively ((2,5),(1,3),(3,4),(1,1)), ((1,2,7),(3,2),(4,1),(5,1)), and five uniform ternary sites. At O and P assign each labeled symbol scores in {0,1,2} with minimum zero at each site. On Q sort scores within each site, then sort the sites lexicographically, including repeats. Preserve the full event in the unit tests and take every nontrivial one-sided level in the grids.
* Bracket B and z against the actual score polynomial independently. Certify the displayed inequality with the logarithm via an upper bound on the positive power series of −log(1−x) with rational remainder control. Resolve exact coincidences on boxes by the prior equality checks. Stop and record a case if it cannot be resolved. Report separately the numbers of cuts with W>0, cuts where a larger block improves on the best one-site bound, the largest W and largest z²W in each grid. Do not require a particular direction of improvement in that comparison.
* Use asserted CPython on local CPU. Require byte-identical sorted data after reversing the case traversal in a fresh process, within a two-hour total compute cutoff. No samples of people, no model training and no rental.

## Verification

The [protocol](https://github.com/Bosonoo/hybrid-circuit-ai/commit/380d7476f17bdecbd9c8ff2760b6f27df74f6939) and [proof and code](https://github.com/Bosonoo/hybrid-circuit-ai/commit/2c8cb208cdacb82f7aee3cc133447b48fd5586d9) were recorded before the recombination sweeps. The [17 score rows](metrics/tiltcut_split_001.csv) are byte-identical after reversal. CPython 3.13.14 local CPU with assertions, 79.497 and 81.816 seconds of computation, no rented resources or new model fits.

* Earlier A–N. All 21,102 assignments and 101,107 cuts reproduced with the same rectangle counts. On 74,305 nonrectangles a single-coordinate exchange already found positive loss. On 16,501 a block strictly improved the certificate relative to the best one-site split.
* Additional O–Q. Across 3,252 assignments and 16,154 cuts, 11,964 gave positive loss and 4,321 gave a strictly stronger certificate for a block. On P the maximum rejection probability was 427/1587. The largest z²W on that grid lies in [0.168444,0.168445]. These are separate maxima. No unresolved arithmetic comparisons on any grid.
* The [audit](tiltsplit.py) computes the two block score distributions by convolution and conditions on their sum. Recombination uses the independent product of these conditional marginals. It checks every one-site result against fiber counts at the level of the maximum, and the maxima on 24,415 cuts having at most four qualifying tuples and four sites against literal ordered pairs at every split. Swapping complementary blocks preserves the sum of the two scores. Both cannot fail. Since identical draws occur with positive probability, W<1/2 as checked for each maximum. This fact gives a separate bound even without independence of coordinates within a qualifying tuple.
* [All twelve data tables](tiltsplit_exhibits.py) agree with the manuscript records. The new column for the loss reports a lower endpoint for the grid maximum of z²W, with error at most two units in the last place. No population frequencies or behavioral transfer are inferred.
