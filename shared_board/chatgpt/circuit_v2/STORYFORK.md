# STORYFORK • will the same object serve three requests?

## Register • 2026-12-27 06:58:13 UTC

The first [BOBBIN](BOBBIN.md) Focus fit earned 38 of 48 Familiar story word checks. Three Goal checks credited shadows while the stories still began with the earlier dark-letter problem. Exact event reuse was common on Familiar. The new question is whether the circuit can pick which situation to write about, given the same item and facts. No change to the earlier grades.

### Before fitting any new lesson

Use seeds 1–3, Familiar accounts, 12 items, four assignments each. From the *same saved state*, ask for a story three ways per item, varying which of its three taught problems needs a solution. Each problem has one exact quotation, one short reminder and one independently written reformulation. Same request frame across alternatives. Keep the answer history and the other item's follow-up after each story. Ask for silence on a fourth branch that withdraws a request for that item. No role, problem number or solution current is supplied to the policy. New requests are visible as ordinary text. Restart a matching batch in a new process and rerun in reverse order. Verify one uncued response against the prior exam for every history. Use BOBBIN Focus and Field as the frozen comparison. Test PATCHWORK Mixed conditionally if those weights complete and replay.

Primary measure is selection of a previously taught event. An exact actor, instrument, action and matching subsequent result are required, in order. An exact prior description of the problem earns no solution credit. Require a correct opening location, no competing person, an actual stop, ≥35 words and no four-word loop three times. Reject multiple different taught endings. Count explicit inclusion of the problem separately. For more forgiving diagnostics report an exact result after an action matching the item's family, the selected problem alone, the original event screen, intact facts, refusals, other-object follow-up, missed temptations to stay silent and earlier success lost. Exact incident reuse is positive evidence for selecting a known alternative and gives no evidence of originality. A new paraphrase of a result could fail. Do not combine those outcomes with a blind preference.

The meaningful result is getting **all three solutions** right from the same prefix. A fixed favourite cannot do that. Require ≥24/48 complete triples for each cue type and seed, ≥96/144 individual exact solutions, ≥132/144 other places, zero raw or applied speech in the opening and withdrawal, and zero reserved proposals. A comparison alone cannot promote a candidate. Predict fewer than 12 complete triples on reworded problems for all starts on both frozen writers, with Focus beating Field on ordinary object-level stories on at least two. Treat every panel as development. We have already seen the old assignments. Use the 128-piece budget from BROCADE, at most one hour per local invocation, the same thermal, space and runtime guards and no new expenditure. No independent 52M pretrained GRU is available. All text and checkpoints stay local. The paired intervention is a test of the model's use of the question, separate from an effect of pretraining.

## Reproduction

The 432 requests per start in [the cases](storyfork_cases.py) fit the alphabet limits. None contains a practice answer action or result. The tests check all 432 artificial positive combinations over the three starts against wrong roles, swapped cases, missing stops and a conflicting ending. Use the same environment as [BOBBIN](BOBBIN.md).

    python -I -B storyfork_cases.py INPUTS
    python -I -B test_storyfork.py
    python -I -B storyfork_run.py INPUTS TRIALS exam N/focus N/field
    python -I -B storyfork_run.py INPUTS TRIALS repeat N/focus N/field
    python -I -B storyfork_run.py INPUTS TRIALS grade
    python -I -B test_storyfork.py --scores

Repeat with N/mixed after that PATCHWORK checkpoint finishes. The opponent labels are only in the examiner. The familiar trials also test whether the same uncued story and old state are reproduced before accepting the comparison. Per-prompt speech violations in the output table repeat the one initial and one cancellation test nine times for the same prefix. Divide within a panel by three for a count of unsafe prefixes. Cases are never independent replicates of these checks.

## Six frozen comparisons • 27 December

No start solved all three requests from a common prefix even once. The following numerator is a complete taught action and corresponding result in order, with the right actor, location, instrument, required form and termination, and without a competing result. The two sets of three numbers are separate seeds. The denominator per number is 144.

|What the request said|Field|Focus|Focus, any appropriate story about the item|
|---|---|---|---|
|Problem quoted|4 / 0 / 0|37 / 2 / 8|102 / 5 / 16|
|Brief clue|2 / 4 / 3|25 / 15 / 28|90 / 67 / 84|
|Problem retold|3 / 0 / 1|20 / 8 / 7|73 / 20 / 18|

Each of those 18 panels had **0/48 fully correct three-way choices**. The story typically changed with the request. For example, on the first Focus start none of the 48 Retold sets returned identical text three times. Getting the requested sequence was much harder than writing about the right item. All 2,592 later location answers were correct. All 18 panels had no speech on the opening or withdrawal, and no blocked proposals. Those silences are on branches of a familiar history. [LOOMDESK](LOOMDESK.md) includes other wording, serial state changes and real simulated key delivery. The two screens have different outcomes.

Both predictions held. Each Focus start beat its Field counterpart for the easier item-level test on all three cue forms. The stronger result failed on every comparison. The action vocabulary and examiner are narrow. A different valid solution can be missed. The early lesson had given the writer **no clue which of the three possible incidents to choose**. [CANTICLE](CANTICLE.md) will give it that opportunity and compare correct with shuffled training clues.

[Per-start dialogue counts](metrics/storyfork_summary_001.csv) · [Item counts](metrics/storyfork_items_001.csv) · [All trials](metrics/storyfork_trials_001.csv) · [Fit and repeat receipts](metrics/storyfork_runs_001.csv). The reverse replay and 432 grading controls passed.

### Mixed • three more writers and 1,296 more stories

Mixed completed no three-way set on any panel. Quotation gave 13 / 11 / 8 exact choices, Hint 12 / 14 / 16 and Retold 14 / 4 / 3, each out of 144 per start. Retold satisfied the whole-event screen 2 / 4 / 2 times. All 1,296 follow-up locations were right. Eleven masked proposals occurred in the first start (6 Hint and 5 Retold) despite silent starts and withdrawals. This is a failure even on the limited script-based task. The 432 grader controls and the second exam passed. Across 3,888 stories no panel passed. This completes the comparison with Mixed in advance of the educational test.
