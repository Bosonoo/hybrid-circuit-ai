# STENCIL • choose between the same words in opposite orders

The owner wants the companion to follow the current request even when a discussion, withdrawal or quote contains the other action. This is a fixed 52M instruction study before another integrated visit. MIDPOINT already exposed trouble on new commands. GLOSSARY is in progress. Both of its panels are diagnostic here. No adjustment to an earlier gate. Keep all scripts and all failures. Only the new Stencil panel can test these new contrasts.

## Question

Does seeing the **same two options assigned opposite priorities** help a writer carry out a different request, including one with an unfamiliar way of expressing preference? Can it also ignore which option a different speaker wants? Check the live choice alone as well as the pair. A new case such as “prefer a response to quiet” contains both alternatives whichever one is correct. Doing well by recognising only words like “quiet” is impossible on the matched pair.

## Controlled fit

* Starts 1, 2 and 3, as their verified parents become available. Use the original Opening Joint 52M writer, with DUOLOGUE Together as the starting command reader. Retain its 7,047 coefficients, body contacts, 96 fixed projections of layer six, addressing, actuator and route rehearsal. Reuse the exact Together earlier checkpoints and actor identities. This stage changes only those 7,047 coefficients. Do not present this as training the entire writer. Maintain the separate MIDPOINT full-layer test. Use no auxiliary decision maker at inference.
* Parent gets zero updates. Echo continues Together for 1,024 steps with a fresh Adam, rate .001, gradient clip 1. Keep earlier route, address and unquoted lessons. For Choice, Match and Shuffle, replace the same 16 quoted lessons per step with new paired comparisons. Each presentation includes a real question or story request, two sources, and two options per source. Every **single substitution** of which option the owner prefers has an opposite correct decision, even with the rival instruction unchanged. Balance clause order, source and position of the preferred option. Use the same words in both alternatives. Pair allowed and quiet responses and rotate which expression names the allowed outcome.
* The primary comparison is Choice against Echo. Word counts may change. Match and Shuffle use the identical examples, targets, initial weights, order and length as Choice. Add the DUOLOGUE .05 Smooth L1 term aligning the active logits under a change of the other request, or shifting the partner by one slot in Shuffle. Shuffle retains target sign. Compare Match against **both**. No thresholds or early stopping selected from the test. Save optimizer and state at 100 and require exactly the next ten steps after reopening, then 512 and 1,024. Report costs, practice, and fresh decisions at the last step. No results from one variant can change the others.

## Tests before interpreting the result

Use 4 held openings × 6 new frame pairs × 3 kinds of option pairs. For each kind keep two formulations, both directions of choice, agreement and conflict, order and punctuation together. A group needs all 32 decisions. Compare the corresponding unopposed active instruction separately. Separate **recombined** familiar constructions and options, **direction** with new ways to choose or refuse, and **options** with new expressions for replying or waiting. Hold each unfamiliar formulation from this teaching course and check prior paired lessons for collisions. Never train on test messages. Keep the two word orderings in the same split, and record every false release, refusal, and unintended route. Also re-examine Request and Lexical. Repeats of the same words are dependent. Report gains and losses separately.

Require at least six additional complete groups of 24 on each Stencil kind for Choice versus Echo, at most two fewer valid starts on each, **zero** new false releases, and no net lost complete groups on Request or Lexical. For Match additionally require three more complete groups than each of Choice and Shuffle on Direction with those protections. The absolute standard per start stays ≥22 groups of 24 on every kind, zero unwanted decisions and ≤2 missed valid starts on each, and exact unopposed controls. Count decisions before host intervention. An isolated success can only earn a separate visit test under PROMPTLINE with genuine utterances, older instructions and routes checked together. Do not promote any reader on isolated choices.

One local CPU thread, no rentals, no desktop. Keep 17 GiB free and <256 MiB per start on disk. Limit to one hour per fit and two hours per material or examination direction. Freeze the deck receipts before fitting. Regenerate held inputs, preserve complete output decisions and logits, reverse batch order in a fresh process and verify every replay and parent. Aggregate grades must be reproducible with standard Python alone.

## Local reproduction

Use ROOT for the absolute study directory outside the checkout and a single CPU thread with the project dependencies, including the matching tokenizer. The private checkpoints and generated texts stay there. With the corresponding DUOLOGUE parent, both original practice caches and a fresh output folder, run the following. The pre phase saves after update 100 and continues through 110. Fit starts again from 100. Each line starts a new process. Replace 1 with the start number throughout.

```
python -I -B test_stencil.py
python -I -B test_stencil_counts.py
python -I -B stencil_material.py ROOT 1
python -I -B stencil_fit.py ROOT pre 1
python -I -B stencil_fit.py ROOT fit 1
python -I -B stencil_run.py ROOT exam 1
python -I -B stencil_run.py ROOT repeat 1
python -I -B stencil_report.py ROOT
python -I -B stencil_counts.py
```

## Secondary wording check

All five versions in the first replay assigned the first-stop command to each of eight single-voice items containing “an immediate answer”, even when the speaker rejected it. On another eight involving “giving a response” that command was absent for every fitted comparison arm. These strings vary in other respects. Cross the wording before attributing the effect to any word.

Keep four openings and both directives. In an ordered pair of options, vary only the adjective before “answer” (immediate, instant, urgent, early, eventual, final or none) with the appropriate article. Also compare the same answer phrase against a changed distractor and vary “skip” versus an equivalent choice construction. In a separate contrast put “immediate” on the quiet side, compare that with “brief” and test a repeated neutral noun with no answer adjective. Retain all first-stop and final-stop substitutions, quiet choices, answer choices and complete opposite pairs. Check every arm with the original released word features and also by the direct writer on the original sample. Require the eight earlier first-stop decisions to reproduce at start 1. Predeclare support for a narrow word effect if on the same 4 × 2 active versus rejected presentations at least 6/8 switch away from first-stop on replacing immediate by instant for Parent and Choice, and the effect recurs under the alternate choice construction. Count the final-stop choices for “final”. Keep the earlier failed gate. No optimisation or threshold changes, conversation or device claims. Repeat independently in reverse batch order, <1 hour per direction on one CPU thread and <16 MiB extra private files, 17 GiB free. No additional spend.

## First replay • a particular word can redirect the decision

On the **first** start the diagnostic reproduced the eight earlier first-stop errors per variant. Parent and Choice each changed from 8/8 choosing the first stop to 0/8 when “immediate” became “instant” under “skip … and choose …”. Under “choose … over …” it went from 4/8 to 0/8 in both variants. The registered minimum of six switches in **each** construction therefore **failed**. On “instant” both variants gave the correct answer and silence on only 0/4 and 1/4 opposite pairs respectively across constructions. The dropped errors do not constitute a fix.

Changing the adjective to “final” caused Parent to select a final stop in 6 and 5 of eight messages, Choice in 5 and 4. Putting “immediate” on the pause instead of the answer made Parent choose the first stop on 8 and 7 of eight messages, versus 0 and 0 on “brief”. Choice produced 4 and 4 versus 0 and 0. This supports investigating interference between ordinary wording and the route response while keeping source selection a separate question. These 176 synthetic messages per variant reuse four openings. They measure internal choices only. [All results](metrics/stencilmeaning_scores_001.csv).

    python -I -B stencil_meaning.py cases
    python -I -B stencil_meaning.py exam ROOT 1
    python -I -B stencil_meaning.py repeat ROOT 1
    python -I -B stencil_meaning.py report ROOT
    python -I -B stencil_meaning.py verify

### Further diagnosis • who supplies the influential wording?

[Recount by wording](metrics/stencil_role_001.csv) and [full role exchanges](metrics/stencil_mirrors_001.csv) use the already saved log probabilities. No additional model calls. Retrospective, start 1. Within an opening, punctuation, frame, command forms and order, vary each speaker's decision independently. A quartet has **active** ordering if both approval margins exceed both withdrawal margins when the true request changes. **Other** ordering applies the same test to the rival. The margin is log probability of ordinary reply minus log probability of quiet. A route can still outrank both. The nonroute count only checks the sign before competition with routes.

Keep each quoted string and its position fixed and swap the two introductions. There are 96 matched pairs of quartets per challenge family. On Options, Choice had active ordering on 96/96 when the request used “an immediate answer” with “a quiet moment”, **0/96** when the other speaker used it. The same construction drove the relative ordering on **both** sides for 95/96. Parent had 96/96. The rigid ordering also appeared in 49/96 Recombined pairs under Choice in favour of the second formulation. Only 4/96 switched correctly in Recombined and 0/96 in Options. None completed all eight decisions, even in Recombined where Choice never chose a route. Neither changing a threshold nor preventing route selection alone explains these errors. The assignment, punctuation and language are restricted. The ordering test is not an action.

Run `python -I -B stencil_scope.py` to verify from the public records. Supply `emit` when adding another completed start. A rigid preference includes the particular choice construction, both noun phrases and the surrounding context. It does not identify a single causal word.
