# RELAYCAR • where does a correct step become an incorrect journey?

Frozen diagnostic 2026-12-24 18:58:54 UTC, prompted by [RAILPASS](RAILPASS.md). Known at registration, on the circuit's Self course the 32-leg perfect counts were 717, 916 and 374 of 920. The third misses the 75% mark. The first gave zero at baseline, the second 821. A prefix can end because a specific one-step problem is weak or because an earlier action changes the answer to a perfectly familiar problem. The two suggest different lessons.

Use all four RAILPASS arms for the three seeds in both architectures. No fit or new selection. For each route compare the measured Self history with the sequence obtained by composing this same checkpoint's **independent predictions** for the next given service and its own last station. This second number is an offline examiner calculation. The table is built from all 529 post-training **choices**, never labels. No table enters either model. Mark a tie unresolved. Require agreement with every actual first step. Count only the prefix through the first error. At the first miss of either path, the route so far is identical and correct. The same current question has four outcomes.

* A mistake in both is a first loss shared with an isolated one-step error. Report how many agree on that wrong answer. It need not have a single cause.
* Correct independently and wrong continuously is a loss in context. Correct continuously and wrong independently is a rescue. Neither says whether recurrence, a side effect of previous answers or numeric precision is responsible. Keep decisions on perfect prefixes separate from scoring against inputs after an earlier mistake.
* When both are still correct, continue. Count perfect prefixes for **each original arm separately**, even past the other arm's first loss. Report the four paired counts on 32-leg completion and cumulative first-fault totals, including losses after one path has already failed. Keep the already graded successes and failures. Include all 920 cases and all ties. These are controlled repetitions of 115 starts per seed.
* Predeclare a reason to prioritise reducing cross-leg interference if the independent calculation recovers ≥10% of all 920 versus continuous on at least two circuit starts in a course and ≥50% of first divergences are losses in context on those starts, without a net loss of more than 2 points on another start. If the independent composition fails the original gate too, accuracy on a single step is also insufficient. Neither calculation earns a companion pass. Predict the frozen circuit's losses on seeds 1 and 3 are mainly in context. Expect more one-step limitations on Self. No change to later stopping rules.

Use `python -I -B test_relaycar_public.py` after building the GROVER and RAILPASS tables. Local CPU, no new observations, expenditure or machine learning dependencies.

## All 24 conditions • 2026-12-24 19:07:54 UTC

One correction to the motivating example. The first Separate circuit completed **one** 32-leg journey, not zero. Zero was its Frozen score. This was visible in the saved result. Use the exact totals below, including for [RETURNTRIP](RETURNTRIP.md). The third Separate circuit got zero.

| Circuit | Actual | Isolated decisions composed | First loss only in context | First loss in both | Rescued in context |
|---|---|---|---|---|---|
|Frozen|0 / 821 / 0|920 / 920 / 680|920 / 99 / 883|0 / 0 / 30|0 / 0 / 7|
|Separate|1 / 912 / 0|920 / 920 / 920|919 / 8 / 920|0 / 0 / 0|0 / 0 / 0|
|Self|717 / 916 / 374|810 / 920 / 680|140 / 4 / 421|61 / 0 / 101|41 / 0 / 75|
|List|488 / 319 / 61|867 / 290 / 256|394 / 198 / 502|36 / 294 / 262|8 / 245 / 119|

Every column above is a count on 920 paths per fit, not conditional probabilities. At the same first error the earlier answers on both paths were identical. A rescue at that point can be followed by a later error, so these columns do not sum to either path's full failures. The three groups of first loss plus perfect completions by both paths do sum to 920. Both bottlenecks matter. For Self on seed 3, 421 first errors appeared in context even though that single answer alone would have been right. But isolated choices also miss the 690 complete threshold, reaching 680. Separate clears that calculated threshold everywhere. Frozen, Separate and Self meet the criterion to study the effect of the past on a new command. In List, the second fit loses 29 under isolated composition. The GRU Self fits are already perfect, both continuous and composed. None of the GRU conditions met the requirement to prioritise this change.
