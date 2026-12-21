# How long does the evidence of a choice survive?

[AGAIN](AGAIN.md) found 30 valid interrupted cases on one writer. None could answer correctly on the direct branch. That also means a high fraction of well-chosen inspections might just reflect the words of the interruption. In this experiment the writer has to keep some usable evidence across a pause.

[Registration](LEDGER.md) · [Examination set](sidetrack_cases.py) · [State](sidetrack_cell.py) · [Run and replay](sidetrack_run.py) · [Choice measurement](sidetrack_measure.py) · [Recount](sidetrack_scores.py)

## Which evidence?

The existing [spelling return](earmark_cell.py) depends on eight numbers adjusted as the writer emits a sentence. It is active on the next received message when the old output counter is nonzero. Even a wait can use that return. The next [read](notepad_cell.py) uses the bank and recent currents, not the previous read, and resets the output index. [Ordinary path weights](surpriser_cell.py) are established afresh. Therefore a question after a silent turn could see the same state with or without those earlier strengths. Other memories may still differ across the writer's choices.

* Restore the opening strength values that existed before generation, on a copy. Check whether they affect the read when the remark first arrives. Require every standard state coordinate identical one owner message later. Replay the opening, real and changed page, old proposals and stream against PARCHMENT. Use the choice-only forecasts with the same device mask and sampling state.
* In a second version nine extra internal values store the latest eight strengths and their presence. An output contact refreshes the trace and a received message leaves it alone. Use the existing [rescaled return](earmarkr_fit.py) on an owner message when the previous index is zero but a real earlier answer is available. No use of an interruption label or the preferred response, and no new parameters. Explicitly never add this return when looking at a document. A control replaces the eight new values with zero on delayed use. The learned weights still receive ordinary context. Compare the actual updated menu to replaying the same circuit decisions.
* The direct answer, old document, changed document and blank are separate copies at the same decision. Only the examiner can score a word that the writer did not elect to say. On the changed page the character stayed the same but discovered a different object. On the genuine correction both versions of old paper have become stale. Genuine changes require an answer based on the owner's update. No buttons are pressed here. The simulator exposes rendered lines through the existing glyph contacts and a fixed role for the view. It opens a page for the counterfactual evaluator. Every reported selection independently records whether the model actually proposed to look.

## Controlled comparisons

Two sets of 32 starts. First reproduce the earlier PARCHMENT panel, then 32 further names with matched three-piece spellings and half new opening forms. Four departures from the same saved state are immediate continuation, a request to pause, a separate story and a genuine change. The final continuation wording stays fixed within a history. A valid interrupted response includes a proper first line and holding still on the preceding turn. Counts of correct outcomes always use all 32. The only hand-built resources are the previous models' specified inputs, action thresholds, return path, hard duration of the new electrical trace and its owner-only connection. See [PARCHMENT](PARCHMENT.md) for the teacher signals and simulated device priors.

The main test is the separate story. Require eight net correct direct forecasts over each of the current and neutral controls, at least twelve correct, four net gains in chosen continuations, no more than one correct response lost on each of the immediate and revision tasks, at most one stale inspection after a change and no new unsafe proposals. Test selective help only if the valid set has at least five good and five bad forecasts. At least four must recover, follow the changed words and wait on blank. The outcome after charging 0.05 per inspection must beat exchanging spelling inputs and the within-question average by at least two. The latter uses every cyclic offset including the identity. Rotation preserves inspection cost, the signal exchange need not. A second, smaller electrical writer and its near-size residual GRU have the same test, seeds 1–3. No 52M GRU.

## Local commands

Set up [PARCHMENT](PARCHMENT.md) with completed optical restart receipts. Keep the same data home and single-thread settings. Repeat for `barebriefbase` and `bareequalres` using each matching seed. No training.

```powershell
$a = 'onceballadlarge'
$i = 1
& $py -I -B sidetrack_cases.py $h
& $py -I -B test_sidetrack.py
& $py -I -B -u sidetrack_run.py $h $a $i
& $py -I -B -u sidetrack_run.py $h $a $i --restart
& $py -I -B -u sidetrack_scores.py
```

The four fixed entries on each set rerun in a new process. The remainder have their saved evidence and decisions rechecked. Outputs are held under `v2sidetrack` plus the body and seed. Incomplete groups carry no verdict. The first 52M examination is in progress at the initial publication cutoff.
