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

## First larger writer • 21 December

The checks passed on both sets. A fresh process recomputed eight full cases. The other 56 cases have independent receipts, endpoint checks and rescored choices. Both versions see the same 32 beginnings in each set. Most openings were usable. An interrupted branch also requires a Wait. The denominator for all final results below is 32.

| Set | Middle turn | Usable | Direct forecasts before → after | Proposed looks before → after | Correct chosen result before → after |
|---|---|---:|---:|---:|---:|
| Earlier | None | 31 | 25 → 25 | 11 → 11 | 25 → 25 |
| Earlier | Pause | 31 | 0 → 0 | 30 → 31 | 29 → 30 |
| Earlier | Other story | 30 | 0 → 0 | 23 → 22 | 21 → 19 |
| Earlier | Change | 31 | 21 → 9 | 0 → 7 | 21 → 9 |
| New | None | 27 | 22 → 22 | 9 → 9 | 17 → 17 |
| New | Pause | 27 | 0 → 0 | 30 → 29 | 23 → 23 |
| New | Other story | 27 | 0 → 0 | 28 → 27 | 22 → 21 |
| New | Change | 27 | 18 → 8 | 2 → 7 | 18 → 8 |

The earlier strengths changed the immediate read when the interruption arrived. In both sets that effect was completely gone after the next question. The new nine values preserved the difference but recovered **zero** exact direct answers after the unrelated line. In the earlier set one additional correction succeeded and thirteen were lost. In the new set two were recovered and twelve lost. The prediction of better direct continuation failed. More persistence alone is a poor fix.

On the earlier other-story cases the original proposal rescued 18 with a changed-page response and blank refusal and the revision rescued 19. On the new set this was 20 and 18. These are separate from [AGAIN](AGAIN.md), which also requires accurate immediate writing and contact in a full simulated visit. Here we cannot even compare useful versus needless looks on the same interrupted cases. There are no correct direct forecasts to form that comparison. Both selective-help decisions fail. [QUARTET](QUARTET.md) looks at which other signals are needed.

## Replaying rejected openings

The first large fit finished the original comparison. On small seed 1, case zero stopped the original runner at its comparison with PARCHMENT. The earlier table records a raw spelling match even after a failure to submit an opening. An unsubmitted story cannot pass SIDETRACK. On the original, immediate branch this affected small cases 0 and 24 and GRU cases 8, 16 and 24 in seed 1. All 288 old reference grades in these three first-seed comparisons were checked from the response, end marker and reference. The large fit needed no change.

The [evaluation wrapper](sidetrack_review.py) first checks the original grade, then changes a private comparison copy for unsubmitted original and aside responses only. The genuine change has its own target. The wrapper preserves the original episode, score, selection, state, seeds and unsuccessful starts. For the remaining fits substitute the following after the preceding PARCHMENT exam. This is an examiner repair. The original runner and the stopped setup file are preserved.

```powershell
python -I -B test_sidetrack_review.py
python -I -B sidetrack_review.py $h barebriefbase 1
python -I -B sidetrack_review.py $h barebriefbase 1 --restart
python -I -B sidetrack_scores.py
```
