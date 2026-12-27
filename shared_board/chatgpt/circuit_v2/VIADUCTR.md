# VIADUCTR • can a better lesson on individual facts carry through to longer paths?

## One revision, before fitting

[VIADUCT](VIADUCT.md) established a sizeable gap between examiner deposits and the same words passing through the learned contacts. At four edges, reading the correct number of times after settling and sharpening gave the weakest start 31/48 four-way groups on “in”, only 14/48 on “at”. Blind stopping did worse. Test teaching reliable **single relationships**. Keep the previously measured settle and sharp variant intact, including the 0.55 stopping rule, six-read cap, 64 × 256 signed bank, key assignments, unmasked 4,096 spellings and counting the look-ahead read. There is no reason to raise the number of passes until all three starts have usable evidence.

### Intervention

* Take each of the three PATCHWORK Mixed parents. Keep all 52M writer parameters, association addresses, 32 hidden word currents, spelling mapping, all memory sizes, gate inputs and all state updates except deposit weights fixed. Within its 12,490-coefficient mixing section, permit only offer, accept, source, target and saline to train. No trained query, read or action path changes. The second saline output controls writing. Verify the first one, which controls the question, stayed exactly fixed. All models are functional copies of existing weights. No change to parent files.
* **Before** is the frozen model. Compare **Direct** with **Keep**. Both practise on exactly 384 updates of 16 accounts, 4 disconnected facts per account, equally often “is in” and “is at”. No training line contains a chain. Randomise objects and order. Train from a blank state on the squared difference between the single-read 256-value answer and the correct spelling and header for each of four source addresses. Also penalise remaining header current on the four unrelated terminal lookups, weight 0.25. These are extra structured targets and supplied source addresses. No supplied relationships when making an evaluated deposit. No true depth or destination list available for blind propagation.
* Both fits also see the exact same unrelated rehearsal line at each example. **Keep** adds twice the mean over valid words of squared distance between the first and current write distributions, including the hold option. **Direct** computes the same objective with zero weight. Same initial weights, examples, optimiser and compute path. The old activity targets are training-only. Adam at 0.0015, norm clip 1, FP32, deterministic one CPU thread. Save 100 and require equal steps 101–110 after fresh-process restoration. Always score final 384. No other compensations. No 52M GRU trained on these associations exists. This comparison is between deposit lessons on the same author, with a fixed propagation mechanism.
* Compare before and after on **all** original “at” and “in” groups, including the failed second start. Fresh panel, independently generated opposing histories at each of the six lengths with new start, intermediate and end words assigned to those roles. Also a syntactic shift to “sits in” on exactly those fresh worlds. All 120 evaluation names are outside the 87 scheduled location-practice words. Some appeared in prior language training. Separate the two wording conditions. Also measure the original one-pulse, normal-header two-read mechanism on 96 independent synthetic accounts containing two owners and two places each. Require all four spellings when probed with the two correct initiating addresses. Report damaged as well as improved accounts. No talk, typing or generic reasoning pass inferred.
* **Main criterion** unchanged for the two original language conditions. At least 36/48 complete four-way matches on each depth 1–4 in each form per start, at least twelve additional successes over two reads at 3 and 4. No more than two lost old account groups for **retention**. For a **transfer** decision require the same 36/48 floor for fresh “in” and 24/48 for “sits in” at each depth through four. For a **Keep advantage** require at least three fewer lost earlier account groups than Direct each start, with no more than two fewer four-edge successes on any panel. Earlier weak results count even if we improve here. Examine longer failures separately. There is no schoolbook credit for supplied queries as conversational understanding.
* Practice hashes for starts 1–3 begin d6edaa76, fec61d4b and f7c170b7. Case digest 48aa7e12. No charge, 17 GiB reserve, 3,600 seconds per fitting or replay phase per start. One variant of the contact lesson, no further search on these exams. I expect the plain location grammar to recover substantially on the second start. I doubt the new wording and preservation criteria hold across all three. Failure on the direct version would mean we need to inspect what was deposited before considering how to deliver more steps through the author.

## Outcome

**All three Keep starts passed this test.** The extra lesson is about storing unrelated locations, never walking a chain. Only 1,617 existing coefficients changed. All three now support a four-link return on at least 45/48 groups in all four panels. A group needs both objects right in both opposite worlds, through the exact end symbol. The examiner provides the two input addresses. The 52M parent has yet to interpret a question or produce a single word in this experiment.

|At length four, 48 groups each|Before|Keep|Early stops before → after, of 192 destinations|
|---|---|---|---|
|is in|43 / 11 / 40|47 / 46 / 46|8 / 74 / 7 → 0 / 0 / 0|
|is at|38 / 7 / 35|47 / 45 / 46|16 / 113 / 17 → 0 / 0 / 0|
|fresh names and arrangements|48 / 5 / 43|48 / 47 / 48|0 / 110 / 7 → 0 / 0 / 0|
|same fresh worlds, sits in|29 / 0 / 37|48 / 48 / 48|37 / 176 / 19 → 0 / 0 / 0|

The weaker second start had 1/48 complete sets of deposited links for “sits in” before, 48/48 afterwards. Its recovered destination pairs make a useful case for inspecting **what gets written** before deciding the system needs more thinking time. At length five on “in”, Keep got 47/48 on each start. Six reached 48/48 on each. Six is also the maximum number of reads. A six-edge success cannot establish that it would have stopped there unaided.

On older four-answer accounts the original and Keep got 96/96 on each start. Direct got 91, 96, 84. My expectation that the transfer and preservation requirements together would block Keep was wrong. The separate claim that rehearsal itself always earns a measurable gain failed. Direct already preserved everything on start two. Keep also trails Direct by one on its worst four-link panel for that start. No claim of a unique circuit advantage. This study changed the **training loss** within one model, with no comparable 52M GRU.

The next test is [ARCHWAY](ARCHWAY.md). It has to find a starting point in the question, distinguish an immediate from a final request, recognise when to stop, and stay quiet when asked. Keep the two grades separate.

### Reproduction

Use the existing local Mixed parents for starts 1–3. Single deterministic CPU thread with the matching tokenizer. Training and repeat checks run as separate processes. Six exact restorations, 10 matching optimizer updates each. All panels replayed in reverse run order. No charge.

    python -I -B viaductr_cases.py
    python -I -B viaductr_fit.py INPUTS pre 1 2 3
    python -I -B viaductr_fit.py INPUTS fit 1 2 3
    python -I -B viaductr_measure.py INPUTS exam 1 2 3
    python -I -B viaductr_measure.py INPUTS repeat 1 2 3
    python -I -B viaductr_measure.py INPUTS grade
    python -I -B viaductr_counts.py

The [decision](metrics/viaductr_decision_001.csv), [all 216 measurements](metrics/viaductr_summary_001.csv), [old scores](metrics/viaductr_retention_001.csv), [rehearsal contrast](metrics/viaductr_contrast_001.csv), fit, curve, earlier, runs and per-group items tables support the offline recount without weights.
