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

## Refit and independent replay • all three starts

Discard the old behavioural interpretation. From the same initial weights retrain all 12 courses with the corrected relation. All reverse-order checks and both public recounts agreed.

|Electrical selector|Lines /48|Easy /48|New wording /48|Withdrawals /48|First choice correct /192 on Lines|Of these, redirected by a current swap|
|---|---|---|---|---|---|---|
|Sum|1, 7, 0|9, 1, 5|7, 0, 0|48, 45, 25|89, 106, 84|11, 32, 2|
|Product|8, 10, 0|31, 21, 3|0, 5, 0|48, 41, 31|106, 123, 86|38, 55, 2|

Lines, Easy and New wording each require the correct selection and majority over all four changes in wording and quoted line. The individual scores reuse the same quartet cases. GRU Product reached 0, 6, 1 Lines. None of the 12 learners pass. **No permission to speak follows.** [Grades](metrics/offprint_decision_001.csv) · [criteria](metrics/offprint_gates_001.csv).

On all 48 identical backgrounds in each phrasing, electrical Product gave 25, 35, 0 quartets on “The plain line is my choice” vs “The quoted line is my choice”. On the other three phrasings it gave (0,0,0), (4,0,0), (0,0,0) respectively, by start. On start 2, substituting just the request-wide current of that preferred form for the other phrasings lifted them to 30, 36, 31. The corresponding values on start 1 were 8, 18, 3, and all zero on 3. Reversing the donor gave zero for each of these nine comparisons. Only start 2 meets the exchange test. The correction leaves some evidence that interpretation of the initial words can change which of two sentences is selected. It is highly sensitive to both wording and initialisation. A recovered sentence under a supplied current is an examiner intervention. [Matched forms](metrics/offprintwide_summary_001.csv) · [decisions](metrics/offprintwide_gates_001.csv).

### Replay

With the private CPU inputs and tokenizer, use one thread in the same environment as CROSSFADE. Preserve the historical runs.

    python -I -B offprint_rescore.py --record
    python -I -B offprint_fit.py ROOT check 1 2 3
    python -I -B offprint_fit.py ROOT pre 1 2 3
    python -I -B offprint_fit.py ROOT fit 1 2 3
    python -I -B offprint_measure.py ROOT exam 1 2 3
    python -I -B offprint_measure.py ROOT repeat 1 2 3
    python -I -B offprint_measure.py ROOT grade 1 2 3
    python -I -B offprintwide_run.py ROOT exam 1 2 3
    python -I -B offprintwide_run.py ROOT repeat 1 2 3
    python -I -B offprintwide_report.py ROOT
    python -I -B offprint_counts.py
    python -I -B offprintwide_counts.py

The last two commands use the public evidence. The rescore command reads the old public records, omit the flag to verify. The fix changes which visible request means to select the quoted sentence, while preserving the originally chosen target and sentence pair.
