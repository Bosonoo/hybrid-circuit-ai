# When listing works and acting fails

**Frozen reproduction.** The prior side review identified a failure on the 52M model. I matched all 3,456 stored response hashes, original grades, permission strings, lengths and whole-history flags for the two panels, both readouts, two wiring choices, all nine fits and all six branches per row. Those are repeated tests on a small number of synthetic histories. The answer slots are parallel outputs over six practised verbs. No clicks or free prose are involved. This analysis changes no gate.

## What changed when we asked to play

Every large model with local wiring made three proposals on all 48 new-question histories. Here **correct** refers to the three words before permission. **Lost** means list right and play words wrong. The remaining error columns describe those losses. ACC means copying the correct last event into the middle while keeping first and last.

|Seed|List|Play|Go|Lost|Repeated|ACC|Only reordered|Outside set|All six|
|---|---|---|---|---|---|---|---|---|---|
|1|48|1|0|47|47|47|0|0|0|
|2|46|0|0|46|19|6|6|21|0|
|3|48|6|0|42|42|14|0|0|0|

On the familiar wording the same fits listed 48/45/48, proposed 48/46/48, authorised all 48 each and completed 48/45/45. On the new wording, bypassing the mixing stage reproduced the same 144 local play records. The event in slot two survived 1/0/21 times. Permission and content both failed. A refusal alone cannot explain the missing event. The first seed's very regular error does not describe the other two.

The large across-row fits on the new wording listed 40/44/41, proposed 31/39/7, authorised 48/0/0 and completed 15/0/0. Small local circuits proposed 0/11/15 and matched local GRUs 2/0/0. All six failed as a set on every one of those small and GRU trials. A repeated and an outside word can coincide in general. They never did in the main 135.

## When mixing helped

On the revised course, list scores pooled across the nine family and seed combinations were 329 vs 288 familiar, 14 vs 214 earlier long, 4 vs 186 fresh four and 0 vs 6 four with changed wording (local vs across, each out of 432). Across won all nine matches on both four-event sets with familiar questions. Bypass took both of those across scores to zero. Each layout uses a supplied row order. Retaining the middle word and recognising a request to act are separate tests.

## Reproduce

Run `python -I -B middle.py ROOT` with the original private simulated runs, following [ALMANAC](ALMANAC.md) and the revision in that same document. Use `--build` for missing summaries. The verifier requires the original decks and fit alphabets and compares every public answer fingerprint with its six raw proposals. [Rows](metrics/middle_trials.csv), [sums](metrics/middle_totals.csv) and [revised pairs](metrics/middle_revised.csv) contain no private story text. The next diagnostic would fork before the question and change one group at a time. No evidence yet for permanent erasure or transfer to real action.
