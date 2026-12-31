# TWOMATCH | How few assignments are needed to disprove a common additive explanation?

31 December 2026 UTC. Secondary analysis for the [linked exceptions](FOURCORNERS.md) and [new layouts](FOURCORNERSR.md). Earlier results, including the [order calculation](SAMEORDER_RESULTS.md) and all failures, stand. Use the same existing synthetic models, outcomes, geometry and controls.

## Prior information

While J–L fitting is running we have monitored the number of checkpoint files, without reading J–L learning curves, answers, orders or logits. The first layout group G–I is known. An exploratory search on G–I for two incomplete assignments giving a conflict on one rectangle found such pairs in all nine principal comparisons under both the ordinary and copy-excluded definitions. The first search insisted on an immediate donor collision across the two sides and missed H2 ordinary. Allowing all pairs recovered a witness there. Our initial script stopped at a comparison against a period-separated rather than decoded diagonal. We corrected the formatting check before identifying these pairs. We have not measured full frequencies or the 43 alternatives on either group. The predictions below apply only to J–L.

## What is a conflict?

Take one labeled two-by-two rectangle. Fix the models, source partition, direction and scoring rule. Each matching produces a pattern of four paired hits. Each hit imposes the strict inequality for its donor identities in [the order formulation](SAMEORDER_PROOF.md). Remove the whole pattern when it has all four hits. The other three-hit or smaller patterns are individually explainable. Count an unordered pair of distinct matchings if the union of their retained constraints on this rectangle admits no common ordering. The same pair may count on different rectangles. Denominator per comparison is six times N choose two, including zero-contribution cases. Also count conflicts in which the incompatible sources would immediately reuse one column or one row.

For each comparison compute the total C over six rectangles, the number of rectangles with C positive, each contribution by orientation and the sum of lower bounds on losses using conflicting pairs. Report original and copy-excluded scores separately. Copy exclusion changes the hit pattern before completeness is assessed. The restrictions apply only to one rectangle at a time. The rest of each matching remains intact.

## Decision before opening J–L

All nine fresh comparisons must meet the old perfect-practice and donor-uniqueness conditions and have C positive on both definitions in the main decayed forward physical condition. A single zero rejects the joint secondary prediction. A stronger comparison separately requires C larger on both definitions than the respective maximum over 43 alternatives on each comparison, with ties reported. Report how often the witness necessarily uses incompatible row or column assignments under the immediate-collision test, without making that a criterion. Check prior R bounds on G–I. No substitution for earlier all-assignment, best-assignment or monotone combination tests. No inference of population significance from matching counts.

## Verification

Compute local frequencies by projecting assignment counts onto quadruples of source choices. Accumulate counts by common ordered row or column pairs and opposite two-edge paths. Recount by an independent matching traversal and alternate grouping. Reverse the matching order and source reconstruction. Give a pair of actual ranks in each positive primary case. Verify witnesses against the original predictions and check that the union contains a strict cycle by a direct graph test. Prove the two-path criterion, a bound on the number of incompatible pairs and a lower bound on the common loss. Test small examples against exhaustive pair comparisons using graph cycles, including shared assignments, mixed successes, duplicate local patterns, empty and saturated cases, ambiguous decisions, direct conflicts and numerical limits above 32 bits. Record all departures and failed checks. If a small witness cannot be found, do not infer existence from a larger optimum.

Permit 3,600 seconds per cohort for both full passes together, 32 MiB of added records per cohort and at least 17 GiB of free space. One local numerical thread, no changes to fitting or use of paid resources. No downloads of datasets or models, private material, external communications or devices. Reproduction and small methodological tests are separate from first measurements.
