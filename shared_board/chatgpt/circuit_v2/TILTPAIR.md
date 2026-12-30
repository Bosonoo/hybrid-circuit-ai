# TILTPAIR | What if at least two words must qualify?

Secondary study after [TILTMASS](TILTMASS.md). All eight earlier products are known, including the gaps between the observed and restricted columns. In particular on the two uniform bits and on the three uniform ternary sites, cuts isolating two tied best completions at one site suggested a sharper question. Keep the earlier test and its outcomes. No changes to learning experiments.

## Predictions

Use the additive scores, product reference μ, alphabet minimum probabilities rᵢ, event F of probability p>0 and optimal exponential bound C from [TILTMASS](TILTMASS_PROOF.md). Set Qᵢ equal to the **reference** mass of the projection deleting site i. Define

    B(u) = min ∏(1+uᵢv)/v over 0<v≤1.

For fixed F predict C/p≤B(u) with uᵢ=Qᵢ/p−1. For every rectangular F, i.e. an arbitrary product of nonempty subsets, the factor should be best possible for this event, using equal gaps on deviations. Thus the relevant number of available completions may vary by site.

For k≥2 let j be an index with largest rⱼ. Put wᵢ=1/rᵢ−1 as before and replace just wⱼ by 1/(2rⱼ)−1 to get w'. If F contains at least two words predict C/p≤B(w'). There should be strict slack for three or more qualifying tuples. If the alphabet at j has two symbols of probability rⱼ, the new factor should be sharp under this restriction. This includes arbitrary uniform products, even with unequal alphabet sizes. On k fair bits this predicts exactly the unrestricted factor on k−1 bits. For unequal probabilities without a minimum tie no general sharpness is predicted for this last bound. Keep the one-site case separate.

## Verification

1. Reconstruct the full TILTMASS assignments A–H. Cross-check their multiplicity counts, weighted polynomials and previous multiword maximum intervals. For each one-sided cut test the projection bound using the actual reference probabilities and test the new event-count restriction for k≥2. Record box versus other cases and count saturation separately. Keep any unresolved certificates.
2. New cases. Use uniform draws on I (2,3), J (2,3,4), K (3,4,4), L (2,2,2,2,2), M (3,3,3,3), N (2,2,2,2,2,2,2). At each site take all nondecreasing score lists on {0,1,2} with minimum zero, including all ties. Do not sort sites. Examine every one-sided nontrivial cut. Compare to the proposed bound B(w') and require a witness reaching it in every such product. Classify F independently of its probability. Check whether any extremal multiword event is outside the two-tuple class. Report the highest measured ratio among cuts with at least three qualifying tuples, without interpreting it as a proven optimum.
3. Rational bracketing. Use the earlier score-polynomial method and a distinct monotone optimization of B. Handle equality algebraically by inspecting rectangular scores or the optimizer at v=1. Include a two-letter spectator, nonbinary sites with ties, heterogeneous weights and a full event. These are finite controls for an analytic claim.
4. No model training. Two hours combined CPU on the local machine for the two complete checks. Assertions on, processes fresh, second traversal reversed and sorted output identical. Save results and any deviations. Earlier grids are descriptive checks in this follow-up, even when a particular derived statistic is new.

## Calculation

[Proof](TILTPAIR_PROOF.md), [audit](tiltpair.py), [six controls](test_tiltpair.py). Run CPython with assertions. Begin from the archived TILTMASS input whose digest the program checks. The study script compares to archived results by default. Use --write only if creating the first output.

    python -I -B test_tiltpair.py
    python -I -B tiltpair.py
    python -I -B tiltpair.py --reverse

For the symmetric grids the alphabet symmetries sort letters within each site. The code retains permutations of sites as separate inputs. The new table counts every trial cut at an occupied level except the maximum. Values in millionths bracket each extremum. A zero pair of endpoints under three signifies no event with three qualifying tuples. The sentinel −1 is reserved for the exempt one-site bound. Count equalities by exact rescaling of a rectangular witness, or an exact rational endpoint certificate.

## Verification

The [prediction](https://github.com/Bosonoo/hybrid-circuit-ai/commit/67f08de56192ef20db54f5888a47f9f11805d95a) and [proof and code](https://github.com/Bosonoo/hybrid-circuit-ai/commit/bd4c8467a2cd9698e39786d2d36662e33dbec2cc) preceded these checks. The 14 [score rows](metrics/tiltcut_pair_001.csv) were identical after reversal. Asserted CPU runs of the verification stages took 21.651 and 21.986 seconds, respectively, in CPython 3.13.14. No paid compute.

* Earlier eight reference products. The 75,240 labeled one-sided cuts and all eight multiword maximum brackets reproduced. Among these cuts, 21,196 were boxes, 3,592 reached the projection bound and 182 reached the two-word bound under the conditions of that comparison. For example, three uniform trits gave the claimed second constant in [9.696152,9.696153], against the earlier restricted upper estimate 12.96. Of the seven applicable products the new bound was met in B, D, F and G. It was not met on C, E or H. The theorem does not claim tightness there.
* Six fresh products. There were 4,524 score assignments, 25,867 cuts, 2,895 distinct polynomial/level pairs within grids, 5,606 rectangular cuts and 933 equalities at the projection bound. Among 25,548 multiword events, 43 reached the second constant. All six products had at least one. None of the 24,623 events with at least three words reached it. No unresolved inequality in either grid.
* [Exhibit check](tiltpair_exhibits.py) adds two tables and recalculates the uniform restricted optima in the reciprocal variable. The first join attempted to read the earlier support size as words, corrected to its actual field points. All eleven table data sets then reconstructed. Neither sweep, its settings nor its scores changed. Run with --check and the complete manuscript figures.json to compare all exhibit records and the normalized series.
