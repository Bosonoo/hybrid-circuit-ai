# Did it misunderstand the change or the question?

The one-read 52M SPINDLE said OK to both branches of all 36 longer stories in the [added set](ORCHARD.md). Zero of those 36 histories produced the correct object on both branches. At the older wording and objects the score was 26/36. PARLANCE asks whether a small change to the follow-up can alter what the same stored history yields.

## Example

A request concerns a printer with a thimble. In one branch the person wants a badge instead. In the other they suggest a badge but want the thimble kept. The two histories are identical through the draft and the first two answers. The next statement takes one of three forms per intention. One pair is identical apart from **accept** and **reject**. After each actual reply, the very same numerical state faces three ways of asking for the object. Two of those questions differ only in **name** and **label**. The examiner also asks for the protagonist after each response.

The [frozen contrasts](parlance_cases.py) test whether an exact character name often appears in the wrong place. Exact name intrusions exclude generic pronouns, near spellings and other character names. A correct object requires a correct free answer with an end token. The script records wrong updates, reversed branches and replies that retain or change the object regardless of what the person said. The story and corrections use the direct language port. They receive no credit for screen reading or typing.

## Controls

* [Run the original model](parlance_run.py) from the initial prompt for each history. The same noise drives the draft. Use the original printable mask and greedy follow-up setting. At each step the saved answer serves only as a check. The examiner verifies the draft and all eight earlier answers on the original wording.
* Restore the state after the second follow-up. Recreate each acknowledgement from that point twice. From its resulting state, ask all three questions independently. Repeat the original question at that branch point to check determinism. Hash the state and require exact values, labels, stops and unchanged sources.
* Use all three seeds of SPINDLE's small circuit and residual GRU alongside both larger circuit conditions. No training. There are 12 histories for each length, case set, seed and arm. Each six-pair set uses matched objects, with shared sampling noise in a pair. Reusing both the draft and a branch does not create an independent prompt. The older comparison and second set were already examined. The new one-word variants test changed wording. Prior broad pretraining can contain similar phrases.

Per condition require 9/12 histories with both object answers correct, 4/6 object pairs wholly correct and 18/24 later exact names. For a reliable effect on the second long set, one substitution must improve paired choices by at least four of 12 on every seed. Also require at least four fewer name intrusions on every seed for the specific name hypothesis. The [scorer](parlance_scores.py) rebuilds words and stop checks privately. Only classes, settings, counts and digests are published. A better measured response would establish dependence on wording. A failure would leave open whether a different retrieval rule could recover the answer.

## Replay

Use the [SPINDLE](SPINDLE.md) weights, the existing extra [ORCHARD](ORCHARD.md) baseline results and the private data root. Missing panels remain pending. The first run on an empty result folder rebuilds every original answer. Resuming skips the completed sets after checking their receipts.

```powershell
foreach ($model in "onceballadlarge","bareballadlarge","barebriefbase","bareequalres") {
  foreach ($i in 1,2,3) { & $py -I -B parlance_run.py $h $model $i --modes xlong long xshort short }
}
& $py -I -B parlance_scores.py
& $py -B -m unittest test_parlance
```

## What the added one-read cases isolate

The same object question produced different answers when the preceding instruction changed. On the extra 12 longer histories, replacing the new proposal with the earlier plan wording recovered 6, 8 and 6 paired choices in seeds 1, 2 and 3. The corresponding shorter gains were 12, 11 and 11. Keeping the original extra proposal and changing just the subsequent question gave zero net recoveries on each seed. Simply replacing "name" with "label" gave zero too. That reverses my prediction about the dominant source of errors. There was no matching drop in the exact protagonist's name intruding, so no specific evidence for that explanation. See [changes](metrics/parlance_changes.csv) and [diagnoses](metrics/parlance_diagnosis.csv). These are examiner changes of wording. No program rewrites a user's message for the circuit.

## All 432 panels complete

Across the four bodies, three seeds, four decks and nine combinations of wording per deck, the extra long wording gave zero of 12 successful pairs on every original fit. Keeping the question unchanged and substituting the earlier proposal recovered 8, 6 and 7 pairs for the bare large circuit, and 6, 8 and 6 for the one-read variant. That same contrast recovered zero on each small circuit and each small GRU. Restoring the older question only left all twelve fits at zero. The two large bodies cleared the diagnostic threshold for the proposal. None met the stricter hypothesis about a particular name error or the full robustness gate. This is evidence for an effect of language context on these histories. It does not identify which underlying conductance caused it. [All comparisons](metrics/parlance_panels.csv)
