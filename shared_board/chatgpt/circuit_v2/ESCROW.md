# Learn whether to commit a message

[Registration](LEDGER.md) · [Original intervention](CROSSWIRE.md) · [Training pairs](escrow_cases.py) · [Current update](escrow_cell.py) · [Training](escrow_train.py) · [Trial](escrow_run.py) · [Analysis](escrow_scores.py)

A correction and a hypothetical change can begin with the same words. A useful memory has to wait for the distinction, keep answering questions and remember what it heard before. CROSSWIRE let an examiner prevent deposits throughout an interruption. Here the circuit hears the entire message, including the possible change. Only the final decision of what to commit is new. That distinction matters because the temporary change has already influenced the live activity.

## What is learned

At each owner contact take the first 96 normalized embedding currents and six fixed measures of the contact's written shape. A learned linear map supplies both drive and rate. For each of 96 voltages use `v' = v + sigmoid(rate) × (tanh(drive) − v)`. A learned scalar from those voltages chooses whether to commit when the speaker's turn ends. The decision is made before the assistant begins. A positive or zero level admits an update. A negative level preserves the original bank. The control voltages start afresh each owner turn. Ordinary recurrent layers, the speaker current and rolling lag all keep advancing. There is no decision about individual rows. An admission applies to both banks together.

Use one assistant at a time from the [SPINDLE](SPINDLE.md) endpoints. The medium of this trial is direct text with ordinary speaker and end contacts. The large one-read circuit adds 12,288 electrical values for the working copy and 97 control values to the original state. The bare large circuit uses 6,144 fewer. The small circuit and its similarly sized residual GRU have no such banks. The extra 19,873 coefficients on those two are inactive for speech. Identical replies under every switch are required. These are useful negative controls but there is no equivalent large GRU here. The decision does not choose an answer. No previous text is stored by this procedure. The parent's rolling code can itself encode written contacts. It is a form of memory.

## Training and controls

Use 800 Adam updates, 32 synthetic utterances each, step size .002, clip 1 and one explicit label per utterance. There are sixteen change or introduction examples and sixteen paired descriptions, questions or imagined revisions in each batch. Freeze the speaker. Credits for correction and discussion are the teacher's labels. The three courses contain 21,244 / 21,288 / 21,256 distinct normalized messages out of 25,600 per fit. All 769 protected messages and 50 protected whole names are excluded from **new gate training**. This says nothing about exposure of the parent to common terminology or earlier test forms. The interruption is reused in many examples.

* Keep the native state as the baseline. Compare withholding all deposits, the same learned current at six pieces or less, and its value at the end. Prefix controls truncate only the decision. The language circuit always hears the full message.
* Give the ideal decision to a separate diagnostic branch. This can test the limitations of the switch. It cannot establish that the actor inferred intent. Reverse exchanges only the predicted final decision between the opposing messages. It uses a twin unavailable during ordinary service.
* Copy a shared prefix only where every requested action and bank decision agrees. Save and restore numerical state while waiting, then reproduce the next result and state. Reproduce ten updates from 100 during training including all optimizer tensors. The source checks the unchanged baseline against archived unaided replies.

## Evaluation and decision

For each of the two decks and each of name, occupation and object use twelve openings with opposing details. Ask both original questions after a distraction, giving 24 chances. Require the correct word and a stop under the same twelve-contact rule. Compare changing or just considering a change with the question in the same turn. Run this both with and without distraction. The new late test uses six more passages as distractions and six pairs of indistinguishable beginnings. The question comes after confirmation or withdrawal. Finally repeat all 48 [natural HINGE conversations](HINGE.md) with their original 24-contact maximum. An acknowledgement, an answer about the change and a check on an unrelated fact are all generated from the running state.

The narrow criterion requires a gain of four names on each deck, at most two existing correct answers lost per role and deck, at most one extra opposite answer and at most two lost original name changes out of twelve. Both late decisions must be right on at least ten of twelve trials. The number of pairs with both actual answers right must improve by at least three over the first-six control. The full result requires 18 of 24 and eight of twelve opposite pairs for every role and deck, nine of twelve correction and discussion pairs per role and context including late, plus 36 of 48 HINGE histories with all four subsequent facts. Assess on every primary seed. The experimental labels, fixed turn boundaries and lack of physical actions limit all claims.

## Replay

Use [the local environment](COMMANDS.md), original private models and the completed CROSSWIRE parent, HINGE original and ROLLCALL inputs.

```powershell
& $py -B -m unittest test_escrow test_escrow_scores
foreach ($a in 'onceballadlarge','bareballadlarge','barebriefbase','bareequalres') {
    foreach ($i in 1..3) {
        & $py -I -B -u escrow_train.py $h $a $i
        & $py -I -B -u escrow_run.py $h $a $i
    }
}
& $py -I -B -u escrow_scores.py
```

The raw prompts and generated answers stay private. Only the scores, definitions, provenance and numerical receipts are included here. Eight local training and analysis tests passed. Study in progress.

## Initial one-read 52M results

The original name check counts twelve names under two wordings. Seed 1 moved from 4/24 to 9/24 after distraction, seed 2 from 3/24 to 18/24. With new names those scores moved from 2 to 11 and 0 to 8. On seed 2, replacing the learned decision with the correct label moved the latter from 8 to 9. New names after a delayed change were harder. On seed 2 the model had to honour the change in one future and keep the original in another. It got both in one of twelve pairs. Even the supplied gate only got two. In the late decision, which makes two alternatives available before saying which is binding, neither the learned nor the supplied gate got a single fresh pair right in this fit. Do not generalise the original name gain to arbitrary corrections.

## All three primary fits

The same twelve name pairs, phrased two ways, recur between fits. These counts are repeated measurements. Jobs and objects are distinct banks of test items in the evaluation, though the speaker's electrical memory is shared. The result requires complete free generation and stop.

| Task | Seed 1, native → learned | Seed 2 | Seed 3 |
|---|---|---|---|
| Original names /24 | 4 → 9 | 3 → 18 | 5 → 24 |
| Fresh names /24 | 2 → 11 | 0 → 8 | 3 → 14 |
| Original jobs /24 | 1 → 7 | 9 → 8 | 13 → 13 |
| Fresh jobs /24 | 0 → 0 | 0 → 1 | 0 → 0 |
| Original objects /24 | 4 → 5 | 0 → 7 | 7 → 10 |
| Fresh objects /24 | 0 → 0 | 0 → 0 | 0 → 1 |
| Original delayed name edits, both futures /12 | 0 → 2 | 0 → 6 | 3 → 9 |
| Fresh delayed name edits, both /12 | 0 → 2 | 0 → 1 | 3 → 3 |
| Original late name edits, both /12 | 0 → 1 | 0 → 0 | 0 → 0 |
| Fresh late name edits, both /12 | 0 → 1 | 0 → 0 | 1 → 2 |
| Natural conversations, four follow-up answers /48 | 2 → 4 | 1 → 2 | 5 → 7 |

The original delayed proposal was incorrectly adopted 12 / 10 / 0 times, then 0 / 0 / 0. The circuit still applied 11 / 10 / 12 genuine edits, unchanged. The predicted cost in that matched group was wrong. On fresh names there was a cost, going from 8 / 4 / 11 genuine edits to 7 / 4 / 8. One old occupation panel dropped three previously correct answers while gaining two others. Counting only the net score would hide this regression.

For fresh late edits, supplying a perfect commit decision got both future answers right only 1 / 0 / 2 times out of 12, identical totals to the learned switch. The learned decisions themselves were right on both alternatives only 8 / 4 / 5 times. The switch is fallible and a single decision over the whole message is insufficient even with supervision at test. None of the three fits met the narrow rule or the broader test. No job or object claim, and no benefit demonstrated for speaking through a keyboard.

[Recall](metrics/escrow_recall.csv) · [Changes and proposals](metrics/escrow_edits.csv) · [Conversations](metrics/escrow_natural.csv) · [Predeclared decisions](metrics/escrow_decisions.csv)

## All twelve comparisons

[Decision file](metrics/escrow_decisions.csv) now has twelve rows. No fit passed. Each cell lists seeds 1 / 2 / 3. The two drafts from opposite histories share a start. Counts concern actual replies, never an examiner's choice among candidates.

| Frozen speech model | Fresh names before → after, out of 24 | Fresh jobs and objects after, out of 24 each | Strict natural conversations before → after, out of 48 |
|---|---|---|---|
| 52M one read | 2 / 0 / 3 → 11 / 8 / 14 | 0 / 1 / 0 and 0 / 0 / 1 | 2 / 1 / 5 → 4 / 2 / 7 |
| 52M bare | 2 / 0 / 4 → 2 / 6 / 11 | 0 / 0 / 1 and 0 / 0 / 1 | 3 / 0 / 4 → 2 / 2 / 6 |
| Small circuit | 0 / 0 / 0 → 0 / 0 / 0 | 0 / 0 / 0 and 0 / 0 / 0 | 0 / 0 / 0 → 0 / 0 / 0 |
| Small residual GRU | 0 / 0 / 0 → 0 / 0 / 0 | 0 / 0 / 0 and 0 / 0 / 0 | 0 / 0 / 0 → 0 / 0 / 0 |

The two small models have no equivalent writable banks. Running the same gate on those bodies is a negative control. It checks for an unintended way to change speech. It is weak evidence about the relative merits of similarly equipped large models. Both large models also fail badly on two classes of fresh facts. One speech switch can prevent one form of loss while leaving the question of how to express a stored fact open.
