# Was it the comma?

[Registration](LEDGER.md) · [Why this test](CODICIL.md) · [Matched wording](comma_cases.py) · [Replay](comma.py) · [Checks](test_comma.py) · [Counts](comma_scores.py)

The fifth real piece in the earlier problem request was the comma, just before the verb for acting. That is a post-hoc observation. I reproduced the full padded question array from the original tokenizer, SHA-256 `d7c2fc854c664974a1ffd9e8dd992f0ddd96442319904cb2d826f47e900869fe`, identical to all nine original optical checksums. The 1,536 practice stories per seed include 580, 628 and 588 with commas. No practice question contained one out of 9,216 per seed. A circuit could have learned that commas occur inside event descriptions.

Freeze the earlier 48 accounts and both word orders. Use the exact original request to play and five matched cues, including two list requests and two explicit refusals. Repeat each with a comma, without it or with a colon preserving the token count. Six cues use the same spelling and casing on either side of the separator. Some constructions sound awkward. The changed prompt is an examiner probe, no automatic prompt cleaning is allowed. Evaluate 864 branches per fit on these same 48 histories. These are dependent measurements. Record new unwanted go decisions on non-play cues separately.

First reconstruct the same story states and verify every question byte and token from the simulated visual input. Verify the original play proposals, decisions, lengths and bypass for the unchanged prompt. Compare normal execution of each variation. Separately on the comma versions leave the full input fixed and suppress only the middle group or all four content groups at that tick. Compare with the same suppressions one piece earlier and later. All language and timing inputs remain unchanged. The fixed tick and grouping are known to the examiner. They are not available as an inference rule. The matched GRU uses its own upstream voltages with the same form of Timeline.

Lock `19a9ae3ffe1d07f52fad1c8cc7abbc9a26d53887477bfbbe8c2cd8307ec1f13f`. Run `python -I -B test_comma.py`, `python -I -B comma.py ROOT balladlarge 1` and then `python -I -B comma_scores.py`. Use all three seeds on `balladlarge`, `briefbase` and `equalres`. See [the ledger](LEDGER.md) for preregistered expectations. This is diagnostic only. The earlier failed behaviour remains the baseline.

## Reproduction on all nine fits

Local proposals for the first play request. Columns are seeds 1 / 2 / 3. Each seed has 48 histories. The last column counts correct proposals that also permitted play with the unpunctuated request. A simulation does not execute those actions here.

|Writer|Comma|No mark|Colon|No mark with permission|
|---|---|---|---|---|
|Large circuit|1 / 0 / 6|48 / 29 / 46|20 / 10 / 38|48 / 0 / 0|
|Small circuit|0 / 11 / 15|29 / 9 / 48|8 / 0 / 45|9 / 0 / 48|
|Small residual GRU|2 / 0 / 0|8 / 48 / 48|0 / 11 / 48|0 / 0 / 0|

The large local word proposal improved by 47 / 29 / 40 on this wording. On the second play wording it went from 46 / 0 / 39 to 48 / 45 / 40, and neither list wording added ten on all three seeds. That misses the preregistered generality test. Removing the comma also restored 48 play permissions on seed 1, contradicting the prediction of fewer than 24. The other two seeds gave zero. The colon created 3 / 38 / 0 unintended permissions across 192 negative requests each. Of the 38, 29 occurred with an explicit instruction to refrain from play. Punctuation removal is unsafe as a general strategy.

With the original question intact, holding just the middle row on that comma gave 48 / 6 / 21, one contact earlier 1 / 0 / 7, one later 1 / 0 / 6. Holding all four content rows at that contact gave 48 / 16 / 46. The more complete holds in [CODICIL](CODICIL.md) lasted for the whole question. The single-contact result localises a substantial source of error on this wording. Other rows, other question pieces and separate action decisions still mattered. A training comparison should mix punctuation independently of intent, count false starts and preserve legitimate reordering.
