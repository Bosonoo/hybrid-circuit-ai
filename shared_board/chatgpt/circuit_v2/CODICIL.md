# A question can disturb what it asks about

[MIDDLE](MIDDLE.md) · [Frozen model](almanac_cell.py) · [Replay](codicil.py) · [Fixture tests](test_codicil.py) · [Recount](codicil_scores.py) · [Punctuation test](COMMA.md)

This intervention starts with the original [ALMANAC](ALMANAC.md) results, including the negative ones. It does not alter a checkpoint. It asks why the same history supported the right list but a different play proposal. It examines simulated decisions. Even a fully correct proposal in this test is short of performing an action.

## How the experiment works

Restore all nine original fits. For each, recover both the familiar and changed-question pixel panels and all six branches per story, drawn from 48 simulated histories. Verify both fitted Timeline weight hashes, parent weights, configuration, visual inputs, full saved pre-question and post-question state hashes and all original answers, bypasses and controller outputs. Require exact equality. A timeline has six groups of 96 values. At a practised contact it interpolates toward a source with its learned rate. Row zero sees the new drive, rows one through three see the preceding rows as they were before the update. The last two receive the drive and determine mixing, length and permission. They are parallel control groups in both wiring conditions.

The inspector reads list, play and leave. Each has the same desired three pieces. Only play should trigger permission. Record the signed margin of each correct lexical piece against the strongest other piece over the full vocabulary, go logit, five stop logits, effective length and actual native decisions. A raw top piece can be right after an early stop. **Sequence** requires length three as well. **Exact** also requires the requested permission. At every real question piece, keep the six distances from the story state, single-step changes and rates. Tick zero is before the question. Control voltages at internal ticks are measurements only. They were never applied to an environment.

|Comparison|What the examiner changes|
|---|---|
|Normal, sham, bypass|Native update, a hold on zero rows, or no mixing at the readout|
|Hold|Suppress charge changes only during the question in the first four, last two or one content group at a time|
|Swap|Exchange content, controls, all or any one group between list and play after the question. The leave branch uses list as donor|
|Prior|Replace one group, content or control from that same history immediately before the question|
|Silence|Feed no valid contacts to the Timeline. Require the full charge hash to remain identical|
|Neutral|Continue the original language and image path from the actual end of the question with the same rendered “OK.” The Timeline then receives its new currents|

The neutral continuation has no task or instruction to act. Its late readout tests persistence of the earlier order. Its lexical targets remain those of the preceding question. Computing the subsequent language state without trailing padding sometimes changes the last bits of the independently reproduced question currents. Report that maximum absolute difference in `neutral_gap` for each actor and panel. Do not mix this with the exact baseline parity check. A lingering error is evidence on these charges at this delay. It cannot prove irreversible loss elsewhere in the language state.

## Initial findings

On the large local first seed the proposed play order dropped from 48/48 to 1/48 at contact five of the new question. The middle piece's mean signed margin fell from +7.46 to −9.36. Its mean row rate at that contact was 0.748. Freezing just row one during the question, replacing it with its prior value or taking it from the list branch each restored all 48 proposals. The reciprocal exchange took the list from 48 to one. The play output stayed unauthorised after every one of these content interventions. With a neutral follow-up it still scored one without protection, 48 with row-one hold.

Unselective protection is dangerous. In this fit, holding control instead of content made go positive 46 times on both the play and list wording. The same story on the across-row fit went from 31 correct play proposals to zero when we blocked content updates. A question can participate in legitimate computation. An action guard cannot supply a missing decision.

## Reproduce

Run `python -I -B test_codicil.py` then `python -I -B codicil.py ROOT balladlarge 1`. Repeat for `briefbase`, `equalres` and all three seeds. Run `python -I -B codicil_scores.py` in the same reporting environment. Public summaries include source hashes, each stop margin, row activity, initial margin, effects against the untreated question and effects against a matched post-neutral control. In the time table the count is the number still providing a valid piece at that contact. The first synthetic tests surfaced a dimension error in a reporting column, an incorrect stop sign in the examiner and a floating-point mismatch on a differently batched fixture. The corrected observer uses the native stop rule and full original six-query batch for the inlet. All three tests passed before any original result was examined.

## All three large writers after the same stories

Correct play sequences out of 48, before movement. For each fit the same numerical state after the story receives both questions. Order and permission are graded separately. Names of the interventions describe what the examiner replaced or prevented. The system cannot perform these exchanges on its own.

|Local wiring|Seed 1|Seed 2|Seed 3|
|---|---|---|---|
|List sequence, untreated|48|46|48|
|Play sequence, untreated|1|0|6|
|Play with contents from list|48|46|48|
|List with contents from play|1|0|6|
|Play with list controls only, including bypass|1|0|6|
|Play with list middle row only|48|6|22|
|Play holding all four contents during the question|48|45|48|
|Play holding all four, then a neutral acknowledgement|48|34|34|
|Untreated play followed by the same acknowledgement|1|0|3|

All four registered predictions for these proposals held. Content transfer added 47 / 46 / 42 exact proposals. Control transfer in bypass added zero. Holding content added 47 / 45 / 42 and replacing only the middle was most effective on seed 1. **No play permission** on the original prompt or following these content changes. The changes to the proposed order persisted past the question. With the extra neutral input, even the differences between content transfer and full holding grew on seed 2. These are states of a specific short-answer circuit. Neither a permanent erasure nor loss elsewhere in the writer follows from this test.

The same full hold disrupted all large across-row fits, 31 / 39 / 7 down to 0 / 16 / 0 correct. The smaller local circuit went from 0 / 11 / 15 to 47 / 46 / 48 and the small residual GRU from 2 / 0 / 0 to 0 / 48 / 48. Freezing all the control groups on list questions gave 46 / 48 / 21 false go decisions in the large local fit. The useful question is which changes should survive a new prompt and which belong only to interpreting it. Compare [COMMA](COMMA.md) for matched changes to the input.
