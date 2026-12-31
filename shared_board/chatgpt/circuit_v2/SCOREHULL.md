# SCOREHULL | Does the missed answer require a new readout direction?

## Why inspect this alternative?

This secondary calculation follows [SCORECONE](SCORECONE.md). In its first traversal on the [SPLITINK](SPLITINK.md) observations, 84 of 754 successful double interventions in the main Vary cohort include at least one reference which **no** real mixture of the unperturbed and two separate score vectors can make uniquely correct. The 94 individual failures in these 84 pairs all have four-row certificates in that traversal. These are repeated observations. The other cohorts are also known at the level of decisions. We have not yet computed the exact pre-normalization results or measured the geometric lower bounds proposed below.

The tied output map of [the small circuit](writeback_cell.py) applies a scalar normalization and then a linear map with no bias. In exact arithmetic a positive scalar cannot change a winner. But the recorded scores have already been rounded. A class near a face of a convex hull could change its reachability. Also, a simple certificate that two answers conflict need not show that one particular question requires a new direction.

Use no new fits or examples. Keep the supplied second requests, exact same table/start/course/history subsets, state and scoring gate. This study neither relaxes the earlier requirements nor makes claims about untouched data or private models. It checks a mathematical inference for a measured computation.

## Prediction and count rules

Take every pair in J5 in both panels and all courses, both individual reference questions per pair. These are **selected successes**, requiring an ordinary success followed by a successful double substitution. Compare each individual strict reachability verdict with the recorded free result for that question. No joint coefficients across questions for this calculation. Do not select cases by any additional outcome.

Primary check on all nine main Vary cohorts. For every recorded impossible reference, test whether its target still beats every rival with the exact unnormalized readout at 5 and remains impossible for every element of the linear span of terminal residuals at 0, 1 and 4. Also check whether the original four rivals suffice with positive coefficients and nonzero minor vector. Any exception rejects the corresponding all-cases statement. Keep each mismatch. Report both directions of all strict reachability changes in the entire selected set, and all controls and smaller panels separately. In Null the joint intervention equals the direct intervention, so impossible references there would require diagnosis.

## Arithmetic, fixed before inspecting the vectors

Recover trajectories with the original deterministic CPU code. Compare all scores against the saved digests including controls, check the winning labels, verify order, confirm that every chosen terminal residual reproduces the recorded scores in the ordinary floating computation, and repeat in reversed order in a fresh process. Use the original stored binary32 values immediately **before** the last RMS normalization and the original tied embedding entries as finite dyadic numbers. Their inner products in this diagnostic use exact integers after clearing powers of two. No claim of a high-precision replay of the preceding network.

Let H have as columns the three residuals at 0, 1 and 4 and let h be the residual at 5. Form 22 rows B of target embedding minus competitor embedding. Determine strict feasibility of B H w > 0 for unrestricted real w, giving either a direction or a nonnegative dependence on at most four rows. Test B h > 0 independently. Preserve the identities and ordering of the four rivals from the original forward score certificate wherever that certificate exists. Compute their cofactor vector q from alternating signed 3 by 3 minors of their rows of B H. Require a common strict sign after one global sign choice. If it fails, report it separately even if another dependence suffices.

If this works, use the four target contrasts to construct v = transpose(B_four) q. It annihilates all of H. If B h > 0 then v has positive dot product with h. It follows that h lies outside the span and v itself rules out all linear combinations **before** the last normalization in this precise sense. Quantify size by the projection of h onto this direction as a fraction of squared length,

    L = (dot(v,h))^2 / (dot(v,v) dot(h,h)).

Compare with the entire fraction of squared length orthogonal to H,

    D = det(Gram[H,h]) / (det(Gram[H]) dot(h,h)).

Require 0 < L ≤ D ≤ 1. Compute D only for linearly independent columns of H and nonzero h. Report undefined counts. When meaningful give the median and range of L and D, plus L/D. Use exact fractions and ordinary even-sample midpoints before displaying decimal summaries. Compute D also on the other J5 reference trials. D can be large even on interventions whose selected answer is already available from one of the inputs. The direction is a certificate using a known target and its competitors. It is neither a learned representation of an instruction nor a deployable readout.

## Constraints

Use a single low-priority local CPU thread. Two hours and at most 300 MiB additional scratch for calculation and checks. Retain 17 GiB free. No rental, new training, downloads, external messages, owner records or actuation. Publish reproducible programs, anonymous integer sufficient statistics and results on these synthetic trials. Keep all learned parameters and live states outside Git. Use a separate standard-library checker for the proof arithmetic. Keep all negative cases. The results can constrain only the specified spans and observations.
