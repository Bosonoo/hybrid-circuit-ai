# ANCHORLINER • one change to the memory lesson

Frozen 2026-12-24 20:03:28 UTC after all ANCHORLINE decisions, and the first FARECHECK development output on the affected second circuit. Its reported loss disappeared when only the 32 original meeting voltages were protected after the question. That intervention used the examiner. Here the model has to learn how to cope with the question. This is the **one teaching revision** to [ANCHORLINE](ANCHORLINE.md). No extra weights or inputs at evaluation.

## Two practice methods

Start again with the exact six Constant travellers and their freshly initialised Feedback traces and trainable input for the origin question. Same training paths and same order, Adam .01, 512 updates at 64 routes per update, clipping 1, restart at 100 plus ten checks, CPU one thread, no purchase and usual free space reserve. Preserve all held parameters. Add an origin question halfway through each two-step and four-step practice trip. Keep the end question. Show exactly the same directions, targets, earlier answer inputs during practice, number of questions and loss weights. Use half the average cross entropy of the moves plus half the average over the one or two questions.

1. **Side.** Predict the earlier answer on a branch and return to the old state. The early answer still contributes to the loss. The later one cannot teach the circuit how to survive a question.
2. **Through.** Keep the whole state that actually produced the reply. The future loss now reaches the earlier question. Measure the resulting difference in computation. This changes both the current arriving at the next leg and the gradient path during training.

At test both use the identical uninterrupted transition, including the state resulting from an answer. There is no restore, reply-dependent switch, copy of a station, protected extra bank, teacher or supplied right answer. As before, a direction, request pulse, and the traveller's own destination signal held across a question are supplied. The extra state is part of the recurrent learner. No navigation or editing permissions are involved.

## Checks and predictions

* Recover all three one-step panels, then the **original** 2,116 trips, with and without a question at four, donor exchange, erased trace and sham. Use the original thresholds and both feedback carriers. Keep the earlier unmodified Feedback results as a reference.
* Frozen new timetable seed 9451013. For each of the 23 possible first destinations choose four unseen sequences of 31 directions, each shared across all 23 origins as in FARECHECK. Exclude the suffixes of ANCHORLINE, BACKTICKET and FARECHECK. Try the same 2,116 cases with no questions, one question at four, and four at 4, 8, 16, 24. Ask once more at 32. No extra interventions. Keep all predictions in test order including the first travel error. Confirm all scores in a second process in reverse test order. Count repairs and spoils for Through versus Side per path. No grading of the test from training behavior.
* For every seed and both Hard and Soft, ≥90% each recall, ≥75% perfect travel and ≥70% with **every** reply and move correct in the same trip, with ≤2 points lost on each one-step panel, separately in every schedule. Check the same joint requirement on the earlier deck too. Require the original causal attribution test on that deck. For a teaching claim require ≥10 percentage points mean joint gain on the fresh four-question trips, no seed down by more than two points on any fresh schedule, all thresholds above and both carriers. Report progression on the original single interruption too. Score circuit and GRU separately. A null result on a successful control is still a null result.
* I expect a large recovery on the second and third electrical starts, but doubt perfect stability through four interruptions. No extrapolation to language, novel role bindings, a real instruction or keeping track of a plot. [MEETPOINT](MEETPOINT.md) tests what happens if a genuine change is also possible.

Use `python -I -B anchorliner_run.py HOME fit 1/rc/side 1/rc/through`. Then replace `fit` by `exam` and `repeat` separately, and repeat with GRU and other seeds. Check with `python -I -B test_anchorliner_public.py`.

## Twelve verified fits • 2026-12-24 21:27:14 UTC

All 12 fits replayed the ten restart updates and the tests in a separate process. Each score below needs the entire 32-leg trip and **all** replies in the same run. The trials share suffixes, use the same cases across random starts and include an explicit destination carrier. They are not thousands of unrelated conversations.

| Feedback | Learner | Side → Through with four interruptions /2,116, by seed | Repairs / spoils by seed |
|---|---|---|---|
| Soft | Electrical | 19→1,879 · 24→2,112 · 31→1,828 | 1,860/0 · 2,088/0 · 1,799/2 |
| Hard | Electrical | 19→1,894 · 24→2,112 · 30→1,861 | 1,875/0 · 2,088/0 · 1,833/2 |
| Soft | GRU | 1,986→2,113 · 1,623→2,073 · 899→2,104 | 127/0 · 462/12 · 1,206/1 |
| Hard | GRU | 1,986→2,113 · 1,629→2,092 · 899→2,104 | 127/0 · 463/5 · 1,206/1 |

Through passed all the absolute travel, recall, joint, old one-leg and causal criteria in both families and feedback modes. On the old single-interruption Soft comparison versus unmodified Feedback, circuit joint success changed from 2,010→2,015, 621→2,112 and 556→1,766. In the new four-interruption Soft condition the circuit retained all five meeting answers in 2,116, 2,112, 2,116. The other losses were primarily in travelling.

**The electrical teaching comparison failed the no-regression rule.** Without interruption, seed 1 fell from 1,926 to 1,880 on Soft, a loss of 2.17 percentage points. On Hard it fell from 1,948 to 1,896, a loss of 2.46 points. Both exceed two. The GRU cleared the full teaching comparison. The large interruption gains stand, and I was too pessimistic about recall after four questions. How training handles its own answer matters for both types of learner. It remains possible that carrying the revised state, the changed training gradient or both explain the gain.

Audit [paired repairs and spoils](metrics/anchorliner_paired_001.csv), [gates per fit](metrics/anchorliner_results_001.csv) and [full decisions](metrics/anchorliner_choices_001.csv). A test of actually changing the meeting place appears in [MEETPOINT](MEETPOINT.md).
