# MATCHWEIGHT • Does the comparison depend on how the reminders are chosen?

31 December 2026 UTC · Secondary analysis of [the linked changes](FOURCORNERS_RESULTS.md), [the further draws](FOURCORNERSR_RESULTS.md) and [the intact logits](SCOREPOOL_RESULTS.md). No new examples or training. The original gates stand.

## What is already known

Most controls never completed a rectangle after excluding the answer already visible on an intact source. The archived tables suggest a stronger claim. Across both cohorts only one control did so. On J2, cut1 with decay attained 332 complete occurrences, all 332 with the stronger exclusion on all eight decisions. The physical split with decay recovered every eligible occurrence on that panel. Both splits use the same pair of models and hence the same intact scores. If the eligibility sets and local decisions have the stated meanings, every control success is also a main success on the identical assignment and rectangle. This inference was made after inspecting the results.

A claim about partial outcomes does not follow. A control could still get three specific corners right on a trial where the primary split missed one of them. We specify that comparison here before computing the new paired counts. No held data remain in either cohort. The entire follow-up is exploratory.

## Compare the same occurrence

An occurrence consists of one perfect matching and one of the six designated rectangles. It has four paired corners. The target at a corner is different for the two separately trained networks. For each split record a four-bit set of successes. A bit requires both networks to reach their own taught label at the original tolerance. Compare four definitions.

1. Paired correctness alone on both sides.
2. Also require the taught label to differ from both intact predictions in its own network, for both sides. Apply this separately to each tested corner.
3. Also require an intact rival at least as high as the target on both sources, separately for each decision. Require this on both sides.
4. Give the main split the more demanding rule. Its rival in each decision must lead on both intact sources by more than the original score tolerance. A control needs only the second rule.

For k from 1 through 4, ask whether **any** of the 43 controls wins on a specified subset of k corners that the main split fails to recover in full. A control must meet the requirement itself, with no combining different splits at different corners. Let P be the main success set and C a control set for an occurrence. Some k-subset is lost precisely when some C has size at least k and contains a corner outside P. Reverse the question to count occurrences with a k-subset covered by P and by no single control. Both directions can hold on one occurrence. Preserve the individual comparison as well as the stronger comparison with the union over the controls. Count opportunities on every matching, including zeros. Count occurrences once per indicator, even if many subsets or controls witness it.

## Decision and checks

* For each panel and k the distribution-free weak claim fails on **one** contrary occurrence. Require a strictly favourable occurrence as well before reporting a strict gain under every full-support distribution. Allow zero weight and report ties. Keep the original three tables by three starts separate from the next three tables by three starts. Do not estimate sampling error as though the matchings were independent.
* A counterexample permits a common distribution concentrated on it. This says nothing about independently chosen reminders for different methods. The partial comparisons concern the same named corners. A score based only on the number correct somewhere is a different test.
* Rebuild the local support of the four source choices and count how many global matchings extend them. Check totals against the original denominators and the top-choice and score-pooling counts. Check the reversed traversal and include a small independently enumerable fixture. Retain a witness at each failing size and data for rechecking both directions.
* Use CPython on local synthetic decisions only. No model files, external data, rentals or device access. Allow up to two CPU hours including the check. Report any unfinished panel and do not relax the comparison.
