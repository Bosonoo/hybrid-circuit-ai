# OFFPRINT • corrected quotation study

## Record before retraining

**What failed.** For a chosen sentence at position T and quotation marks at M, the historical generator selected the first, plain request when T and M were equal. That assigns the quoted sentence. For example the request “The plain line is my choice” followed by a quoted telescope instruction and an unquoted school instruction was scored against telescope. The intended choice is school. Conversely “The quoted line is my choice” requires telescope. Checking twin consistency, replay hashes and input sensitivity alone could not reveal a shared inversion between lessons and exams. I found this by reading the complete example and locating its desired word indices.

Withdraw the original interpretation of [FOOTLIGHTS](FOOTLIGHTS.md), [FOOTLIGHTSR](FOOTLIGHTSR.md), [CROSSFADE](CROSSFADE.md), [HEADLINE](HEADLINE.md) on quotation polarity. The recorded fits and raw choices remain available as historical negative evidence. This includes the apparently strong 45, 40, 1 of 48 matches under “plain/quoted line is my choice” and the interventions in HEADLINE. Earlier evidence about the input collision, non-quotation tasks and separate negative controls keeps its original scope. No other fit imports the mistaken generator outside these four studies before this correction.

### Freeze for the corrected trial

1. Build the same examples from the pinned courses. Reverse **only** the two natural-language targets on each of the eight paired practice messages per batch. Leave all 32 observed strings, all other labels, order, lengths and seeds unchanged. Keep cancellations at null. At evaluation rebuild the two target sets for the same strings on Lines, Period, After, Easy and Phrasing including all four held HEADLINE forms. Verify each against an independent list of the 48 visible instructions by meaning. Locate the quoted line from the actual surrounding characters, identify the requested one, verify subject word positions and confirm that every historical active target was on the opposite line. Test all original training and held forms, punctuation and directions, plus manually fixed minimal cases and corrupted labels. There is no quote parser, rule polarity, location or target input to a training model or measured reader. This examiner runs offline.
2. Retrospectively score the saved **original** top choice and majority on the intended positions. Preserve the original scores and report both. Use stored mass and original strict rule, not 1 minus the old success. Report exact counts or lower and upper limits on success if rounding gives exactly half. Test for labels that were unaffected and count negative tests separately.
3. Fit OFFPRINT from the same BATONR Mix origins for seeds 1–3, electrical and GRU, Sum and Product. Exactly 768 Adam steps per fit, LR .001, gradient clip 1, no extra loss, identical 32 examples and padding. Compare initial weights, course and surface receipts. Require exact restart from 100 through 110 and reverse-order evaluation with original .00002 tolerance, identical discrete decisions, intervention controls and all earlier CROSSFADE criteria. Rebuild the corrected HEADLINE checks, including the originally nominated syntax, with all corrected Product and Sum fits. Require the same gates. The four forms are observed development forms.
4. No lowering the gate for earlier weakness. The original thresholds are ≥36/48 Easy, ≥24 Lines, ≥20 each Period, After, Phrasing, ≥12 gain over cut marks and return cut and ≥16 gain over rescored FOOTLIGHTSR Edges. Require ≥46 Revoked, ≥44 Only, ≥40 Title, every earlier BATONR minimum and ≤2 net losses per earlier skill. Require ≥8 Product gain on Lines and Easy for a specific relative claim. For the global exchange require ≥96 correct individual Lines and at least half of these transfer to the rival direction. No author, actuator or external system. CPU local, one thread, $0. 17 GiB free, one hour per seed per phase and 2.5 GiB scratch including crossed reruns. Preserve these findings regardless of whether an earlier interpretation happens to survive retraining.

## Historical counts recomputed against the messages

[Data](metrics/offprint_history_001.csv) · [continued](metrics/offprint_history_002.csv). The 48 visible directives were independently specified without the generator. Every paired practice course changed 6,144 targets out of 24,576 messages per seed. The CROSSFADE recount covers 11,520 individual graded choices on five affected panels across 12 fits, with many repeated histories. No decision was ambiguous from the rounded half-mass boundary across all saved scores used. The original null and title labels are unchanged.

| Historical study, direct choices on affected panels | Old four-way matches | Correct four-way matches | Number graded | Correct individual matches |
|---|---|---|---|---|
| FOOTLIGHTS |0|0|1,728|2,777/6,912|
| FOOTLIGHTSR |0|0|2,880|4,966/11,520|
| CROSSFADE |239|21|2,880|4,315/11,520|
| HEADLINE |143|3|2,304|3,583/9,216|

CROSSFADE Electrical Product Lines was 11/11/0 complete under the old labels. The actual requests give **0/0/1** of 48. On HEADLINE form 1, 45/40/1 becomes **0/0/0**. Supplying its internal projections on form 2 had scored 44/41/0. That becomes **0/0/0** too. The original models can follow parts of a taught inverse convention while disregarding what the owner meant. These observations cannot establish how much the corrected training will help.

Run `python -I -B offprint_semantics.py`, `python -I -B offprint_cases.py`, `python -I -B offprint_rescore.py`. Add `--record` to the last invocation to rebuild the historical table.
