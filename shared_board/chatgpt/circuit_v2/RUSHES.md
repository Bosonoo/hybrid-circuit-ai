# Can the linked writer hold a proposed answer without making a commitment?

An incoming message ends, the owner asks another question, then returns to the original work. Linked RATTAN helped immediate stories but its local relationship ended at the next message. Restoring all its earlier signals in FERRULE could suppress wanted replies or start a cancelled story. In SABLE a learned intention had to discover useful relationships and expression from scratch on a different parent. Try a smaller change to the intact linked writer. Aim at remembering what to do and when, independently of fluency. No extra teacher or extra sampling.

Only at its ordinary reply boundary the writer already has two 64-value currents, a reduced forecast of the current activity and a reading of its own relationship memory. Call the concatenation x. For each of 128 values, let a learned conductance choose a mixture of the matching input and a learned signed proposal and another conductance choose how much to retain of the preceding turn's value. Both permissions and the learned proposal see the same input and earlier state. A single initially zero projection of this result can offset the 128 currents used by the frozen spelling interaction by up to two each, plus an offset up to eight on its stop logit at the opening only. Hold the added trace through the answer. The original author continues evolving piece by piece. No activation from the predicted stop is treated as a fact. No second author, extra read, supplied identity, answer, permission, event or tool. Text and speaker markers remain supplied.

Compare the previous writer, the new persistent trace, the same electrical parameters with the preceding trace replaced by the current input, and a 128-state GRU trace with the same projection. In the second control the original 52M state still carries history. No fully matched GRU language parent. All three new fits start with zero output change and practise the same 128 cached FORESHADOW batches selected in WHETSTONE. Every prefix is teacher forced in practice. Only actual emissions at test. Use the usual 1,024 Adam steps, 16 whole histories per step, eight seeded shuffles, learning rate .003 and norm cap 1. Each reply pays half at opening and half on the mean loss over all its pieces including its first and stop. No new labels. Restart at 100 and reproduce ten updates exactly, then retest the suffix of an interrupted response across processes. Prove no change to old parameters and no access to a future token. No rental. Three seeds. Limit CPU to one training job at a time for this comparison.

Primary tests are the 128 previously held interrupted cases, active 96 and cancelled 32, including the writer's two silences and own arithmetic reply. These are reused development panels. Also ask four unseen final paraphrases from ONCUE in their recorded order, one per assignment d. Add 32 fresh histories from worlds 0, 2, 3, 5, 7, 9, 10, 12, with d equal to position modulo four, the same four changes and these four different endings rotated by one. Protect the ordinary 96 immediate common and 96 far stories and three short replies each, and the 96 old skill requests. Compare the same sampled draws across arms, preserve failures, log all reasons. Repeat every scored panel in a separate process. On the standard set exchange only the new trace before the final request between real and imagined changes, other story and cancellation, and separately zero it. Test an identical sham. Keep the actual author values and simulated environment fixed. A gain from a diagnostic intervention is not a policy score.

Require by seed 48/96 broad events, 32/96 whole active histories, 16/32 groups right on all four permission decisions, no story on any cancellation and no extra premature answer. Require ten more events and six more whole active visits than the instantaneous version and the unchanged writer. Require ≥24/96 events without a new cancellation on paraphrases, ≥8/24 events with no cancellation story on fresh histories. Preserve each earlier skill within two correct, immediate stories and each short-answer type within three of the linked parent on both wordings. A drop of ≥10 correct final decisions on exchanging state and zero changes under sham is evidence the new history matters. Require ≥6 more whole standard visits than the GRU for a circuit advantage. Keep story and whole-visit claims separate. Predict better permission decisions and delayed events than the parent, some renewed cancellation errors and no complete pass. A story course can still teach repetition. No credit for general writing, initiative, device or desktop use.

## Implementation

At the turn boundary the two 64-value observations become a single column of 128. The electrical update learns three separate maps from current input and the previous 128 values. With sigmoid retention a and direct fraction b, the new state is a times the previous value plus (1 − a) times the sum of b times the input and (1 − b) times the tanh proposal. The current-only condition replaces the previous value by the new input on both paths. The comparison GRU sees the same 128 input currents. Its trace has the same width. Only the 128 retained values are additional state. The extra zero-initialised projection is recalculated during spelling from that trace. The previous language model, relationship and expression parameters are frozen.

The electrical change has 115,329 coefficients. The GRU change has 115,713. The first electrical fit loads as one 53,310,319-parameter transition with 30,143 live numbers. An unchanged control has a disconnected copy of the same additional capacity. The unassisted evaluation uses a fixed legal alphabet, the supplied speaker convention, one greedy reply of up to twelve pieces for short answers and the original single draw stream at temperature 0.8 for stories up to 192 pieces. The same author gets its own emitted pieces. Only the examiner branches at a saved state. Keep manuscript quality separate.

Files include [electrical change](rushes_cell.py), [lessons](rushes_train.py), [worlds](rushes_cases.py), [free responses](rushes_run.py), [measures](rushes_scores.py), [comparisons](rushes_totals.py) and [independent public check](test_rushes_public.py). From the V2 folder, use the same one-thread CPU environment and private materials as RATTAN. Use indices 1 through 3. Keep immutable restart records apart. Repeat evaluation for linked, carry, now and gru. Scores are only final after an independent replay.

```powershell
$i = 1
foreach ($phase in 'check','pre','fit') {
    python -I -B rushes_train.py $env:CIRCUIT_V2_HOME $i $phase
    if ($LASTEXITCODE) {throw $phase}
}
foreach ($arm in 'carry','linked','now','gru') {
    foreach ($phase in 'check','exam','replay') {
        python -I -B rushes_run.py $env:CIRCUIT_V2_HOME $i $arm cpu $phase
        if ($LASTEXITCODE) {throw $phase}
    }
}
python -I -B rushes_scores.py
python -I -B test_rushes_public.py --public
```

## Fit status

All nine training runs completed 1,024 updates and matched the next ten training steps after restarting at 100. Initial behaviour matched on 336 positions per seed. Saving the additional state is a prerequisite for the interruption test. No scoring claim follows from fitting. The four free generation runs on each seed require a second matching evaluation.

## First persistent trace

The first recurrent trace, seed one, has 96 requested starts and 32 cancellations. With the original wording it opened 12 wanted stories and one cancelled story. Five met the event check. Four met the combined quiet, event and sum check. With the same histories and four other closing questions, it opened 43 wanted stories and six cancelled ones. Seven met the event check and six met the combination. On 24 fresh requested starts and eight cancellations, it opened six wanted and one unwanted, with three events and zero complete. It answered the intervening sum on 51 of the repeated 128 and 18 of the fresh 32. These are opening counts, not an assertion of fluent prose. The other arms and repetitions are needed before crediting the new state. This measurement arrived after the tables for snapshot 81.

## First complete comparison • 23 December UTC

All four branches reached an independently verified repeat on seed one. For the ordinary interrupted wording the 96 requested starts, 32 cancellations and 128 sums came from the same histories. The number of unwanted openings counts actual output after cancellation. A whole visit also demands an appropriate reply during the interruption.

| Condition | Wanted openings | Unwanted | Exact events | Whole visits | Sum right |
|---|---:|---:|---:|---:|---:|
| Current evidence plus forecast | 12 | 1 | 4 | 3 | 31 |
| Persistent | 12 | 1 | 5 | 4 | 51 |
| Current activity | 6 | 0 | 2 | 2 | 41 |
| GRU comparison | 12 | 1 | 5 | 4 | 45 |

Removing the persistent trace reduced the five events to one, exchanging it gave four. With the changed wording the same writers in table order opened 45 / 43 / 41 / 43 wanted stories but also 6 / 6 / 4 / 6 unwanted ones. With the new settings only the GRU completed a whole visit, one of 32. Immediate familiar stories passed the strict event screen 59 / 58 / 51 / 53 times, dropping to 13 / 15 / 6 / 16 on distant wording. Nothing passed the full study. The persistent writer had some useful information but failed to use it consistently, and this evidence does not distinguish it from the GRU.

## All four branches on the second writer • 23 December

Again 96 wanted, 32 cancellations and 128 intervening sums on the same underlying situations. Subtract any unwanted opening from total openings to count wanted starts. Replayed in a separate process. The same statuses and opportunities feed each arm.

| Method | Correct immediate events of 96 | Wanted openings | Unwanted | Delayed events | Whole visits | Sum right |
|---|---:|---:|---:|---:|---:|---:|
| Current evidence plus forecast |70|30|1|4|0|4|
| Persistent |65|27|0|4|0|1|
| Current activity |57|8|0|1|0|3|
| GRU comparison |65|37|0|2|0|6|

The first column uses the strict immediate event grade. These are parallel screens. The immediate and delayed columns are not a matched estimate of the effect of waiting. Erasing the persistent trace left 2 delayed events, exchanging it left 3. Changed closing questions produced 69 / 67 / 68 / 63 wanted openings and 17 / 14 / 14 / 15 unwanted ones. With changed questions only 5 / 5 / 6 / 5 complete events appeared. Fresh histories gave 0 / 0 / 1 / 2. All four retained 23 / 21 / 3 / 24 of 24 for each of remembering, updating, ordinary replies and stopping. No complete visit under any of those three conditions. Retained facts alone cannot establish successful interruption. The second writer fails alongside the first.

## Final fit and decision • 23 December UTC

All results replayed. Last seed in the original, persistent, current-activity and matched GRU order. Correct strict immediate events 71 / 62 / 54 / 65 of 96. On the 96 active delayed cases the authors began 41 / 42 / 36 / 46 times. On the 32 cancellations they began 3 / 5 / 3 / 4 times. The strict delayed event result was 0 / 1 / 1 / 0. No complete primary visit. For the persistent trace, erasure and donor exchange both also gave one event. The single event with the trace in place cannot be attributed to it on these totals.

Changed requests gave 5 / 4 / 7 / 5 strict events and 1 / 2 / 5 / 1 complete visits. Fresh histories gave 0 / 2 / 1 / 0 events and 0 / 0 / 1 / 0 complete visits. On the earlier checks, remembered 24, changed 23 / 22 / 23 / 24, ordinary replies 7 / 8 / 7 / 7, stopped 24 of 24 in each method unless separated. All three persistent fits failed the decision. Holding a trace of the expected next event over interruptions needs reliable control of whether to open, what to remember and when the evidence should affect the next word.
