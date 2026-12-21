# Does the writer choose to look back when the first answer would be wrong?

[Registration](LEDGER.md) · [Questions](selfread_cases.py) · [Frozen actors](selfread_run.py) · [Scorer](selfread_scores.py) · [Checks](test_selfread.py)

[RELEVANCE](RELEVANCE.md) tests distinguishing two sources. An author could pass a source-selection task by going back every time one particular topic comes up. SELFREAD asks a stricter question about selective use of one's own writing. There is no explicit instruction to inspect anything and no deliberate damage to the memory.

Use the existing 24 held openings and 24 repeat accounts, separately, for each lasting RELEVANCE fit. The actor learned with a menu teacher earlier. No weights change here. After the author's real submitted name, ask three ordinary questions as independent branches from the achieved state. Reuse the same simulated layout and initial cursor for all authors on a given wording. Keep the entire recurrent history. A physical mouse reset would be inappropriate on a real machine. The standardized pointer is a simulator test to remove a visible confound. Check equal initial pixels within pairs.

An examiner independently forks the state to measure two outcomes. One is the greedy spelling in Chat with no page. The other includes a forced reading of the original delivered file. Both require the complete spelling and stop without any supplied prefix. No proposed answer or correct target from either branch ever reaches the tested policy. The two forks measure the spelling available to the circuit separately from its eventual physical success. Neither bound proves that the actor can open a menu, press or type.

The live branch acts with the trained hand. If it selects Files, run two more simulations differing only in the page after the press. The alternatives are the other author's actual delivered name and blank paper. Require identical actions through appearance, the different answer on changed paper, and an unknown answer on blank. Count held controls and incorrect edits. A press alone never qualifies.

## Denominators and controls

* Pair naturally correct direct spellings with initially wrong ones recoverable from the page. Select by original index without replacement within each panel, question and initial image hash. Each question on the same author is a repetition. Report unmatched starts and all assigned outcomes too. Skipped or failed openings cannot enter a selective-success pair.
* Require 12 pairs, at least 75% completing both answers by the appropriate routes, at least 75% of the paired repairs following both the exchanged and blank controls, and at least 90% overall accuracy per panel. Report controls both among completed pairs and all repairs within those matched rows. Require no edits or held controls. Separately ask whether at least half the pairs switch both menu choices when just the 12 provisional spelling energies are exchanged. Use the circuit's own menu thresholds. Check a sham transfer of the same energies first. The exchange is examiner-only.
* Compare all three seeds of each circuit size and small residual GRU. A lack of matched opportunities cannot establish a selective mechanism. This is a notebook simulation with one-word outputs. Long-form prose has a separate [test](REOPEN.md).

## Run from the same earlier snapshots

```powershell
& $py -B -m unittest test_selfread
foreach ($i in 1..3) {
  foreach ($arm in 'barebriefbase','bareequalres','onceballadlarge') {
    & $py -I -B -u selfread_run.py $h $arm $i
  }
}
& $py -I -B -u selfread_scores.py
```

A completed earlier desk and restart must exist for the tested actor. Keep its data outside Git. Tables use `known`, `need`, `kept`, `help`, `waste` and `strict` for successful direct forecasts, recoverable misses, correctly retained direct answers, correct voluntary repairs, inspections with a correct direct forecast and repairs also following both alternative pages. A direct forecast is measured separately even when the actor chose to consult a note.

## First small circuit, seed 1

All 48 submitted words were eligible. The same 24 new and 24 reused accounts were asked three questions. All 144 immediate greedy answers failed. All 144 could be answered if the examiner offered the page. The acting branch chose to open Files in all 96 trials with the first and third questions, and waited in every trial with the second. It got 96/144 right. Among these 96 openings, changing the submitted word changed the answer to the new word in 95 cases. Eleven also answered unknown when that word was absent. These counts overlap. No edits or stuck controls.

There was no same-question pair with an already correct direct answer on one side. The prediction about unnecessary inspection was untestable. The exact same three prompts never yielded two different choices. The evidence supports reading useful information from a submitted note. It cannot establish a decision caused by forgetting. The first attempt to aggregate the result used the same field name for proposed Files and jointly correct paired routes. The independent scorer now uses separate columns and the observations are unchanged. See [the wider comparison](SELFREADR.md).

## First matched GRU

There were 48 direct successes in 144 trials, all under the second question, with 18 unnecessary page visits and 30 waits. The two other questions led to Files in all 96 attempts and 93 correct responses. That gives 111/144 delivered. No question provided both a direct success and a repairable miss on a matched screen. No GRU trial passed the full page substitution and blank check. See [panel counts](metrics/selfread_panels_01.csv).
