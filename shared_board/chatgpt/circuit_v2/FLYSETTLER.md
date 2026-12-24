# FLYSETTLER • does a change of rhythm break the belief?

One timing revision of [FLYSETTLE](FLYSETTLE.md). Frozen 2026-12-24 08:13:25 UTC, after all three compact fits and before any training with altered durations. Keep the ordinary FLYSETTLE comparison untouched, including work still in progress. The earlier 24-event gains did not survive 48 events at one more tick of stimulation. We need to know whether rising and falling evidence controls a transition, or whether it merely works on a practised rhythm. This study addresses **duration in ticks**. There is no supplied elapsed physical time. It does not answer the maths and real-time question.

## Paired lessons

Keep the original experimental features, models, correct-holder opening reference at weight 2, 512 original batches of 32 three-event histories, labels at the blank after each visible contact, Adam, clipping and seeds. No state swaps, extra labels, masks or clocks in the forward pass. The 7-value compact circuit and its 7-value tied-input GRU use 211 and 217 parameters respectively, both bounded. Use the earlier three-tick match as a shorter exposure comparison. Keep all three seeds. The 49-value geometry remains a separate FLYSETTLE comparison.

* **Fixed**. The opening still lasts three active ticks followed by one blank. Each subsequent event is visible for four ticks followed by one blank. Nineteen total ticks. This controls for more total practice and directly shows how far the learnable operating point moves.
* **Varied**. Same opening and same number of true and imagined events in the same order. In each history use a random permutation of three, four and five active ticks, followed by one blank apiece. Same 19 ticks, same visible count and four scores on the same target sequence in that history as fixed. Choose permutation separately per example with no reference to which event is true. Keep variable label indices in the examiner. Neither the cue itself nor the data model discloses its duration, its order or whether it is the last event.
* Verify the identical base stream and target order, correct blank indices, participant identity and initial weights. Recreate the first baseline update in the original cadence. Reload a step-100 snapshot and reproduce steps 101 through 110, then every held prediction in reverse panel order. Compare total costs. CPU, one thread, no new financial cost, 17 GiB free floor. Release no controller.

## Held tests

Reuse the earlier three-contact transfer, blank and six-contact checks. Test the same 128 older 48-event groups at three ticks, four ticks and with the longer pause. Use the next 128 paired suffixes, zero-based indices 576–703 in the original shuffled list. A fresh 45-event prefix from RNG 2297933, two real and one imagined in the closing trio as before, suffix disjoint from earlier held groups. All six starting people, both orders. One full group still requires all 12 correct.

1. Same new 48-event histories at constant 3, 4, 5 and 6 visible ticks. Six is unpractised. Count errors versus time.
2. On **mixed**, use fresh schedules from RNG 757381, one per group repeated across the twelve worlds. For exactly the same 244 ticks as fixed, independently shuffle a multiset of sixteen threes, sixteen fours and sixteen fives. Single blank after each. This departs from training's no-replacement triples. Include reversal in time of the same schedules while holding event order fixed. Measure paired correct across both directions. Reversing durations is different from reversing the events.
3. Report first errors, trajectory and final coverage. The count corrected and spoiled relative to fixed and original match matters as well as the mean. Score each exposure from the same starting cue, with only the circuit's own transition. No online alignment to a stored state.

## Call

An improvement on the varied schedule requires ≥96 of 128 complete on the fresh paired mixed test, ≥16 better than **both** the original three-tick and the fixed four-tick lessons on this joint measure, ≥96 on each fresh constant 3, 4, 5 panel, and at most 2 groups lost vs original match on each short or earlier regular panel, on all seeds. Separately require ≥96 at six ticks for extrapolation. For an electrical advantage require ≥12 over the matched tied-input GRU on the joint score, with no more than six lost at any constant 3–5. A fixed fit's success on its practised cadence alone does not count. I expect the fixed operating point to move, some benefits from varied practice, and a failure to pass the strongest tests. No second revision on these results. Any claim about genuine reading, speech, or multiple simultaneous facts needs its own tests.

## Reproduce

Use the [FLYSWAP](FLYSWAP.md) local single-thread CPU environment. For each i in 1, 2 and 3 run `python -I -B flysettler_run.py ROOT i check`. Require the previous FLYSETTLE fit and its independent repeat for the same seed and arm. Then for each arm `slots` and `tied` run `python -I -B flysettler_run.py ROOT i arm fit` followed by `python -I -B flysettler_run.py ROOT i arm repeat`. Fitting either comparison does not alter its parents. Public reconstruction uses `python -I -B flysettler_scores.py` then `python -I -B test_flysettler_public.py --public`.

The first 12 letters in a group encode two histories in order, six possible opening owners each. Letters a–f mean the final choice in that world. An x means no unique choice within the 0.000001 tolerance. The joint result requires both directions of the duration schedule for all twelve answers. This uses many repeated experiences. Treat 128 as the number of paired groups, with only three training seeds.

## All timed comparisons • 24 December UTC

Zero of 128 groups survived both clock orders for every one of the 18 electrical and GRU comparisons. Each group required the same two event permutations with all six initial holders. Neither the original nor the matched fixed and varied schedules support a claim of immunity to dwell time. Individual and constant-clock distinctions remain available in [scores](metrics/flysettler_scores_001.csv) and [decisions](metrics/flysettler_decisions_001.csv).
