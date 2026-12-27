# COUNTERPART • who or where, under the same words of introduction?

## Why

On the [TOPSAIL breakdown](metrics/topsail_roles_001.csv) the held object was usually right before an answer. The electrical Separate starts located it in 566/576 requests about a place but chose the right answer operation on only 292. There were 150 decisions to give the person instead. “Where are they keeping it now?” did much better than “What's the name of its current location?” That comparison changes many things. Ask what happens if “name”, an otherwise useful cue for a person, also regularly precedes a request for a place, and either answer may be asked for in exactly the same setting.

## Registered contrast before fitting

* Use the same three [QUILT](QUILT.md) electrical checkpoints and corresponding matched GRU readers. Update **only** the original command, address and stopping currents in the mixing floor. No new weights, new state, teacher read, external decision maker or extra internal pass. Same OPEN writer inside the 52M family. These are internal tests of the proposed answer, with the writer quiet. All previous gates stand.
* Rehearse QUILT and TOPSAIL practice on every batch. Add 16 groups of four examples with either a reversed target attribute, a rejected attribute and an active one, or a positive or withdrawn request about the same object. In **Narrow**, a question frame in the new material predicts which member is needed. Repeat each pairing. In **Cross**, combine the same two frames and two requests in all four ways. Hold the account, subject, number of labels per operation, total word multiset, optimiser, example budget, earlier lessons and starting weights fixed, and randomise ordering the same way. A richer arrangement creates more distinct questions. This contrast deliberately includes that effect. No conclusion about dataset size in general. Control padding by using the maximum needed across arms. A change to the number of useful words or the rehearsal schedule would confound the result.
* 272 examples per update, 256 batches in the same order shuffled four times, 1,024 Adam steps, .0015, global clip 1. Restart at step 100 in a different process and match 101–110 in full, including optimiser. Check parity against the QUILT parent, gradient flow and matched inputs, prohibit labels from the test reader, replay the exams in reversed order and compare exact results before grading. Freeze all message families and test hashes before any fitting. No selection by intermediate results. One local CPU thread per process, up to one hour per phase per fit, 17 GiB free. Zero rentals, new data, desktop actions or devices.
* Reserve 48 new accounts with two people, objects and locations. Both subjects get a matched owner question and place question, a second version with opposing words and the same multiset, an explicit change from person to place and its reverse, a confirmed question and its withdrawal. Same starting state within the account. No choice of answer at evaluation. All 16 branches including both subjects must pass together. Record whether the right site and requested operation were selected separately. Require silence on intake, no writes on withdrawal and the actual spelling of positive answers. No credit for refusing everything. Check for exact messages reused from practice, report overlap of words. Reusing familiar building blocks in a new construction is intentional.
* On **each** electrical start require Cross ≥24/48 complete groups and ≥6 over Narrow with no more unwanted replies. Require the earlier TOPSAIL place responses to increase by ≥16/192 over Narrow, no more than four earlier TOPSAIL person answers lost in aggregate, no extra earlier withdrawal decisions there or on the QUILT and WATCHWORD panels. Compare the unchanged QUILT reader too. Retain prior QUILT, WORDBRIDGE, WATCHWORD and TOPSAIL requirements for adoption. Passing one component does not authorise a spoken or mouse demonstration.
* If Cross gives at least 12 new groups, 12 TOPSAIL groups, 48 plain WATCHWORD items and at most 24 earlier withdrawal errors in every start, plus the four earlier QUILT minima on two starts, take **all three** into a controlled speaking test. Include prior note, conversation and safety controls. Never act outside simulation or promote a gate failure. Report stopped runs as well as successes.

Prediction. Cross will do better on holder versus location questions that share nearly all their words. Changes of mind about which one is wanted may be harder. A tie favours the original course. This is separate from [STANDDOWN](STANDDOWN.md)'s intermediate supervision.

## Finished • no speaking trial

All twelve updated readers completed 1,024 optimiser steps each, matching their resumptions from 100 through 110. No new writer training. The frozen readers and both courses replayed with identical answers. The new 48-account panel has eight questions per subject, two subjects per account, **768** decisions per fit. The exposures matched all words in aggregate and every answer role. The expanded practice set contained roughly twice as many distinct additional lines within that fixed budget.

|Measure|Frozen|Narrow|Cross|
|---|---|---|---|
|Electrical, all 16 right out of 48|0 / 0 / 0|4 / 4 / 2|6 / 9 / 7|
|Electrical, first four right for a subject, of 96|7 / 0 / 0|28 / 30 / 26|57 / 47 / 33|
|Electrical, new unwanted proposals|20 / 18 / 30|37 / 36 / 21|28 / 29 / 20|
|Electrical, earlier TOPSAIL places, of 192|80 / 81 / 58|147 / 173 / 157|175 / 175 / 156|
|Electrical, earlier TOPSAIL groups|1 / 0 / 0|6 / 12 / 12|13 / 12 / 13|
|Earlier electrical withdrawal errors|4 / 47 / 108|6 / 53 / 42|21 / 56 / 54|

Of the 96 subjects, Cross electrical got **92/93/89** simple person questions and **90/92/89** simple place questions. On the paired request mentioning the other attribute too, the place answers were only **62/50/62**. The role remained challenging when the same words were shared. The comparison GRU reached 1/4/9 → 8/6/9 complete groups between Narrow and Cross. It also failed. The training helped some selections. It did not produce general success at interpreting a change of mind or refusing safely. None cleared the diagnostic gate. This study does not grade real speech or intent.

[Matched totals](metrics/counterpart_summary_001.csv) · [decision](metrics/counterpart_decision_001.csv) · [earlier panels](metrics/counterpart_retention_001.csv) · [course evidence](metrics/counterpart_runs_001.csv).

No rental, device or paid service. With the original data run `python -I -B test_counterpart.py` and `python -I -B counterpart_fit.py ROOT check 1 2 3` followed by the same invocation with `pre` then `fit`. Evaluate with `python -I -B counterpart_measure.py ROOT exam 1 2 3` then `repeat` and `grade`. For a public check use `python -I -B counterpart_counts.py`.
