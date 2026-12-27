# CORKBOARD • where does new wording first break the answer?

### Decision before any mixed wording results

WORDBRIDGE changed how four parts of the same instruction are phrased at once. On the Independent electrical reader, 234 of 288 complete groups on recombination fell to ten when all parts changed. Find the effect of each replacement. Keep all cases, all actions and exact weights fixed. This is a diagnostic on known development examples. It cannot validate improvements on unseen cases.

* Take both fitted courses, both reader types and all three starts. The 96 groups, 288 histories, opportunities to withhold and ordinary earlier words are unchanged. Use the original numerical reader and the old column of strength. No supplied subject, correct path or intended role. Check the hashes of the exact final checkpoints. Verify previous evidence and both endpoint responses to the last stored output on every case first.
* Exchange four parts between the paired forms. The lead containing the item, the instruction to use it, the proviso about missing information, and the withdrawal. This gives 16 branches including the original two. For copying and following a path the fourth part makes no change and repeated observations must agree. Keep the same history, stored state and depth. Test new and old phrases in complementary pairs, replay in a fresh process reversing the conditions, forks and depths. No change in body or bank between test branches. Count per-world raw chosen requests, wrong subject, premature replies, ignored withdrawals, inappropriate state changes and group repairs and spoils separately.
* Primary attribution requires replacing one wording component alone to lose at least 16/96 complete groups relative to the recombined version on **each** electrical Independent start, and restoring just it to recover ≥8/96 against all-new. Also compute the mean paired change over the eight configurations of the remaining three components. Do not add those means as if the factors were independent. Require the same direction on every start. Examine the two courses and GRUs separately. I expect the lead to matter for finding the subject, and the conditional phrase may cause a premature refusal. If no single component passes, report interactions and retain the failures.
* Local CPU. Single thread, no fit, up to one hour per condition and the usual 17 GiB margin. No real input, speech or device access.

## Result • only the opening clause met the whole effect test

Each entry is a **net** difference out of 96. Loss from replacing just that clause in the recombined request, recovery from restoring just that clause on a fully reworded request, mean net loss over all eight backgrounds. These are three starts of the Independent electrical reader. There is a separate [table of losses and repairs](metrics/corkboard_effects_001.csv) per start, arm, course and stage, and [counts by condition](metrics/corkboard_summary_001.csv).

|Part of request|One change|Restored alone|Mean over backgrounds|
|---|---|---|---|
|Introducing the subject|38 / 63 / 31|9 / 14 / 8|24.25 / 34.875 / 20.875|
|Asking to repeat or trace|14 / 49 / 23|9 / 7 / 9|13.5 / 25.125 / 17.625|
|When the fact is missing|29 / 35 / 32|16 / 6 / 15|22.75 / 17.625 / 25.625|
|Withdrawing the request|19 / 5 / 16|0 / 0 / 2|11 / 2.125 / 8.375|

The lead alone changed 77 / 83 / 74 complete groups to 39 / 20 / 43. Yet the two **known** destinations stayed right on 94 / 89 / 96 of 96, previously 96 / 96 / 95. Repeating the input word on all three histories fell from 79 / 83 / 83 to 47 / 26 / 49. Correctly identifying the operation, the missing subject and withholding the unknown answer fell from 89 / 93 / 84 to 48 / 52 / 62. Silence itself stayed much higher. The matched Independent GRU lost 52 / 52 / 55 complete groups too. This explains why giving the circuit time to follow a longer path cannot on its own fix the whole exchange.

I expected a problem with the lead and one with the conditional. Only the first met the whole stated test across starts. The apparent small recovery from withdrawal wording is conditional on everything else already going wrong. On the withdrawal itself the change of wording cost 22 / 8 / 23 groups starting from the recombined version, and restoring it repaired a net 25 / 21 / 31 against the fully reworded version. There are several separate points of failure. No component was supplied to a live reader.

All 12 frozen readers, both endpoint checks and every reversed replay verified, including original proofs and all 18,432 condition groups. No model changes or paid work.

    python -I -B test_corkboard.py
    python -I -B corkboard_run.py INPUTS exam 1 2 3
    python -I -B corkboard_run.py INPUTS repeat 1 2 3
    python -I -B corkboard_report.py INPUTS grade 1 2 3
    python -I -B corkboard_counts.py
