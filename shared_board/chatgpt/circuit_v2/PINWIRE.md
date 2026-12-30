# PINWIRE | Can we measure a high-order response that does not determine the winner?

30 December 2026 UTC. Protocol before scoring. This is a secondary use of existing weights and the new fits of [MIDWIRE](MIDWIRE.md). It leaves the earlier training and complete timing criteria intact. No data-dependent stopping, additional training or trial selection. The general argument, including the lane construction and interpretation of the margin, is in [SMOOTHWIRE](SMOOTHWIRE.md).

## Questions

The alternating score contrast must be of order at most x^r for x=1/n on the r-bit lanes. The leading coefficient could be zero, and responses to the relevant combination could be overwhelmed by a fixed asymmetry of the destinations. Does the first permitted coefficient survive with the correct sign? How far does complete success extend? The first question concerns numerical sensitivity, the second actual decisions. No training or inference receives the required answer.

Use the two original local learners with seeds 101 through 112, all 24 registered fits. The six original learners serve as a separate development comparison. Do not combine these samples. Require public trajectory and final weight digests and all the original restart checks. These are synthetic role signals and score readings. No external intervention on a decision. All teachers are absent. A learned semantic representation or general reasoning cannot be inferred from this task.

## Histories

Use r in {1,2,3,4}. For each choice of r bits take the 2r real trades in the alternating construction. Number the two sites in layer i by 2i, 2i+1. There are 2r+2 distinguished sites. The opening signal identifies one of the initial two. Every subsequent cue has precisely two participants and all sites receive the real-trade signal. Use the original three illuminated samples followed by one blank, including at opening. Site labels serve only to generate histories and read scores. Group identical copies of any inactive site by symmetry.

Let D be 12 times the final state at site 2r minus 12 times that at site 2r+1. Put A_r(x)=mean_b (−1)^sum(b) D(b,x) and B_r=D(b,0). At zero frequency the two distinguished sites with known local markings are still simulated. There is no signal back from them or the other distinguished sites. The public state then evolves as if every site were unmarked and empty. B_r is independent of b. The zero limit is a calculation, not an additional test population.

## Fixed measurements

* Use the stored binary32 weights as exact constants with real nonlinearities and retention update h←(h+9m)/10. Enclose the Taylor coefficients of D in x through r at zero. Require every coefficient of A_r strictly below r to include zero. Record the sign and an enclosure for C_r, the coefficient of x^r, including zero if unresolved. Check the sign and enclosure of B_r. Use a second high-precision evaluation independent of the interval recursion. Disclose inconclusive intervals. A magnitude comparison at machine precision alone will not count.
* For each r and learner report the joint condition that B_r excludes zero and C_r excludes zero. If met then eventually, in exact arithmetic, at least half of the histories rank the wrong member of this pair above the correct one even though an r-way contrast exists. No sign assumption. The **descriptive replication criterion** is all four orders resolved in at least 9 of the 12 fits of each family. Separately require C_r>0 at all four orders on at least 9 of 12 in each family for a consistently directed high-order effect. Keep the other fits. Neither gate can promote a model.
* Check n in the union of {6,12,24,48,96,192,384,768,1536} with {2r+2}, omitting n<2r+2. Record correctness of the destination comparison, strict top score among all n after the last exchange, and correct top through all events including opening. Use the earlier tolerance of 0.000001 in the 12-fold scores. Report paired counts, mean signed difference, worst signed difference and every whole set. A destination tie is a failed comparison. A nonwinning tie need not spoil the decision. Compare the grouped implementation against explicit rosters on the smaller settings. Reuse the tested states only for this independent measurement. The real limit does not impose monotonicity, success at any specified finite n or significance after subdivision by width.
* Measure numerical agreement separately. If cancellation takes the contrast below the resolution of binary64, label the signal instead of equating numerical zero with analytical zero. Where an independent multiple-precision diagnostic is used, label the arithmetic and its reach. A disagreement invalidates the calculation until resolved. The terms of a Taylor expansion depend on fitted weights. No sample of fits proves a sharp population exponent over the architecture.

## Resources and reporting

One local CPU job in one thread per calculation, at most four hours per traversal for coefficients and one hour per traversal for finite scores. At most 128 MiB new scratch. Preserve the 17 GiB free-space floor. Run in both orders. No rental or device interaction. Keep model tensors and temporary states local. Release aggregates, per-history decisions, source and verification material sufficient to regenerate all model parameters from the original public synthetic training generator. Do not reinterpret a failure to meet a gate as evidence that the other gate passed.

## First coefficient checks

The development calculations for the six original networks agree in fresh processes in both orders (124.790 and 126.771 seconds). All 768 individual coefficients were inside their interval enclosures in a separate calculation at 88 decimal digits using exponential series followed by long division. The interval proof uses dyadic lower and upper numerators at scale 2^160 and coefficient recurrences from the derivatives of the two nonlinearities. Reversing the order of the history sum can change the final digits of a vanishing decimal contrast. All lower-order intervals contained zero and the independent magnitudes were below 10^(−58). All 24 background gaps and order-r coefficients exclude zero. Five of the six initial study networks have positive contrast at each leading order. Slots seed 1 has a negative leading coefficient at all four orders. These refer to fitted models at update 512. See [INKWIRE](INKWIRE.md) for why even the complete nonzero check can be possible without learning.

An early finite-width cross-check with different SIMD row positions produced final binary64 digits that depended on the batch permutation. For slots seed 1, r=3, n=12, the two mean estimates were 0.0259171269640759 and 0.0259171269640757. No decision changed. The released code evaluates histories one at a time in both orders and checks every destination difference against the separate decimal calculation. The old multiple-row exploratory implementation is excluded from reported gates. The finite runs and new-seed trials are separate.

```
python -I -B pinwire_certify.py WORK dev
python -I -B pinwire_certify.py WORK dev --reverse
```

WORK is the same trusted scratch parent used by the original PAIRWIRE refits. Use the recorded CPU environment. The development series are in metrics/pairwire_pin_dev_terms_001.csv and metrics/pairwire_pin_dev_contrast_001.csv. k means ordinary power coefficient, except that k=−1 in the contrast file records B_r. Decimal numbers are rounded for display after checking. low and high are integer numerators over the common dyadic denominator.

## Development outcomes • 30 December UTC

Read the [six matched starts](metrics/pairwire_pin_dev_students_001.csv) and [width scores](metrics/pairwire_pin_dev_width_001.csv) separately from prospective replication. At the first width at least six in each order (6, 6, 8, 10), slots and tied respectively made 76 and 72 correct destination comparisons out of 90, 74 and 50 correct final selections and 66 and 46 unbroken selections. At twelve, these three counts were 53 and 51, 53 and 20, and 23 and 10. At 1,536 they were 45 and 45, 45 and 30, and 2 and 0. The 90 are 30 lane histories on each of three fits with recurring training and evaluation data. The denominator is not a number of independent random worlds. The stricter scores count the background as a competitor and earlier trades as decisions.

Of 222 fitted averages over the lanes, seven have a binary64 discrepancy at least 1% of the reference magnitude and three at least the size of the signal. None have opposite strict signs. The twelvefold logit comparisons with tolerance one in a million agree with the independent decimal calculation on all 1,632 fitted histories. The fitted finite traversals took 536.881 and 540.184 s. Both reproduce the published rows. See [INKWIRE](INKWIRE.md) for the initialization control.

```
python -I -B pinwire_finite.py WORK dev
python -I -B pinwire_finite.py WORK dev --reverse
python -I -B pinwire_grade.py dev
python -I -B test_pinwire.py
```

## New starts, both orders checked

30 December 2026 UTC. Seeds 101–112 in each family, 24 original MIDWIRE fits in all, using the same trajectories and weights. The [per-fit checks](metrics/pairwire_pin_rep_students_001.csv), [paired measurements](metrics/pairwire_pin_rep_paired_001.csv) and [summary](metrics/pairwire_pin_rep_summary_001.csv) include every start. All four orders exclude zero for both the leading coefficient and the limit in every fit. The leading coefficient points in the desired direction at all four orders in ten of twelve fits in each family. Both nine-of-twelve gates passed. They concern sensitivity and a large-population failure. They do not require accurate action.

At the smallest matched sizes 6, 6, 8 and 10 for orders one through four, Slots completed 37/48 orders, Tied 35/48. The respective numbers of unbroken histories were 244/360 and 229/360. Only Slots 109 and Tied 107 completed all four. At size twelve those two fits made identical choices to one another on all sixteen fourth-order histories. Both failed every one of the sixteen. At 1,536 sites each trained model at every order preferred the same one of the two designated destinations across the binary settings. This gives half the pair comparisons, with no guarantee on any earlier choice or on other competing sites.

Coefficients required 545.064 and 567.136 s in the two orders. The finite comparison took 2,278.154 and 2,286.117 s to the last model progress line. All 6,528 finite rows and 888 width summaries reproduced. The [precision report](metrics/pairwire_pin_rep_precision_001.csv) includes the initialized controls. Among the 888 fitted alternating means the double-precision result differed by at least the magnitude of the independent reference in nine and had strictly opposite sign in four. None of these changed a single strict individual decision against the millionth tolerance. Do not infer a sign of the leading coefficient from such cancellations.

Run the same commands as for development with rep in place of dev, using a scratch folder reconstructed by MIDWIRE. Also see the [initialized control](INKWIRE.md), [sufficient tail thresholds](FADEWIRE.md) and [post hoc exception search](TURNWIRE.md).
