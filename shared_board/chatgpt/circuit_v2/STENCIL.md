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
