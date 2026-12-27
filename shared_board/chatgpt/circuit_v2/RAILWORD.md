# RAILWORD • how much of the route table did this writer learn?

Diagnostic only. Use the fixed [CROSSTOWN](CROSSTOWN.md) endpoints and their original exams. The first scratch seed's monitor curve was already known at registration. The threshold in [the ledger](LEDGER.md) was recorded before collecting this additional panel. All answers come from frozen full writers with the legal vocabulary available. There is no answer shortlist.

## Two forms of transfer

1. Use all four existing wordings with ordinary token boundaries. Check the 114 independent examples verbatim against the CROSSTOWN return. Grade the 300 practice, 115 monitor and 114 separate questions independently. First piece over the full vocabulary, complete answer including stop, premature ending and ties follow TRAMLINE. The same 529 problems occur under each wording.
2. In the familiar wording only, split the single token for a space-prefixed source station into an actual space followed by the standalone letter. Assert lossless decoding, only one split and one extra beat for every prompt. Compare replacing the source by a fixed different letter before the split. Decode that prompt exactly too. Compare the answer to both the originally scored destination and the one implied by the substituted input. A loss from splitting is confounded by timing and familiarity. A gain would motivate a fair test of this teaching format. It cannot establish a benefit of weight tying. This test never inserts a requested destination. Some substitutions cross practice and test boundaries. Keep them diagnostic.

## Reading the table

Each service should carry different origins to different stops. Count colliding pairs, missing stops and non-rotations. Test the one identity service separately. Report mean distance from the correct destination around the hidden circle over valid answers, with missing replies counted separately. Count a valid answer only with the expected terminator and no tie.

Chain the *observed* answers by looking up the second answer for the first returned station. This is an examiner calculation on the already measured mapping, equivalent to asking a new single-leg question from a reset. Both legs must succeed for strict credit. A second score counts only the final destination. Both scores include failed first calls. Mark as independent pairs only those where both ground-truth questions are in the 114, even if the wrong answer would switch the second question to a practised one. Include total, both held, and both held without a repeated question. These pairs reuse observations. The circuit received no two-leg prompt. Table consistency is weaker evidence than an unaided two-leg reply from a continuous state.

Use the same split by the original problem throughout. The main wording test needs at least 103 complete unseen answers of 114 for each wording, >=90% on both-held two-step chains for each, and all 114 ending correctly on each wording. Require three seeds. The two extra token variants are separate. Keep the smaller circuit and GRU probes in [WAYGLASS](WAYGLASS.md) separate. No equivalent pretrained GRU. No new rental or training.

## Run

Use the training inputs, trial output and evaluator environment from CROSSTOWN. With the original and trial directories given as the first two arguments, run `python -I -B railword_read.py ORIGINAL TRIAL exam 1/fresh`, then `repeat` in a separate process. Repeat for each completed seed and variant. Generate the tables with `python -I -B railword_scores.py` in the trial environment. Check them with `python -I -B test_railword_public.py`. Station letters, output IDs and personal paths stay out of the tables. The synthetic exam itself is in tramline_cases.py.
