# HELDVOICE • will the same writer tell the right story after an interruption?

[Registration](LEDGER.md) · [State and transition](heldvoice_cell.py) · [Branches](heldvoice_run.py) · [Held instructions](interlude_cases.py) · [Scoring](heldvoice_scores.py)

An owner gives a report, then offers another account. It could be a correction, an imagined possibility, another story, or withdrawal of the request. The writer must answer an intervening arithmetic question, then tell the appropriate story or stay silent. The report is gone. This tests direct language, with supplied turn boundaries. No display, keyboard, private transcript or live desktop.

## Design

Use twelve odd-indexed worlds of [FOREPLAN](FOREPLAN.md)'s parent course in each of two wording sets, four directions per world, 96 starting histories and 384 branches per writer. These worlds are excluded from practice and reused in earlier evaluations. Half change the instrument's availability and half change its owner. The four editorial operations use the same potential new report, so content alone cannot decide whether to believe it. The model receives full ordinary input pieces. The unassisted variants use no labels during evaluation. The underlying spelling, contact and clause conventions remain assisted. Global parameters stay fixed.

In addition to the recurrent writer, keep 262 optical feature values, 524 contact values, 192 projected values and one level of commitment in one numerical state. The same [INTERLUDE](INTERLUDE.md) response currents at each turn mix the prior state and the incoming report. The three training labels for that gate are keep, replace and clear. Clearing contributes zero. On the first emitted piece, add `48 max(0,1 − 2 commitment)` to stop. This can still lose the competition. The questions, environmental branching and labels stay outside the model. No forced speech or correction.

Compare an unaided writer, first and latest reports, projecting the mixed evidence afresh, keeping the mixed projections, erasing only the projected trace, transplanting it from the matched opposite and a privileged operation control. The examiner alone supplies the last control. Donor swaps, forced retention and clearing are diagnostics. Nonlinearities can make the two learned versions differ. Neither learns an additional recurrent correction. Compare each with an uninterrupted full report and a pause without competing content. Keep legal vocabulary and stop handling, 0.8 temperature, 192-piece limit and identical random draws. Record proposals before the mask. Rebuild the suffix from a numerical snapshot in another process.

For each wording and seed require all 48 cancellations respected, at least 36/48 complete events for each other branch, at least 32/48 whole groups including the correct arithmetic answer and at most two newly lost unmodified stories versus retaining the first report. Require identical restarts. Give extra credit for keeping the projection only if there are at least eight extra whole events of 144 against recomputation and at least 12 additional donor-compatible actions on the 72 eligible histories after transplant. A conventional action stem and a planted fact are limited mechanical checks. They do not establish good prose.

## Commands

Complete [CUEBOOKR](CUEBOOKR.md), the associated blinded reading on large fits and [INTERLUDE](INTERLUDE.md). Use the original CPU execution environment for these source fingerprints. `$a` is `barebriefbase`, `onceballadlarge` or `bareequalres`. `$i` is 1, 2 or 3. There is a GRU control for the small writer. Large fits use the matched parent within each run, including separate lineage warnings for the rebuilt readers.

```powershell
& $py -I -B -u heldvoice_run.py $h barebriefbase 1 sample
foreach ($phase in "exam","replay") {
    & $py -I -B -u heldvoice_run.py $h $a $i $phase
    if ($LASTEXITCODE) {throw $phase}
}
& $py -I -B heldvoice_scores.py
& $py -I -B test_heldvoice_public.py --public
```

The lightweight CPU-only build initially tripped the prior environment check. The original build running on CPU accepted it without relaxing the check. The small sample ran 1,501 author ticks across eight arms. Count complete measurements only after an independent replay. All local.

## First small writer

No full groups. On familiar wording the planned version completed 0/48 real changes, 10/48 imagined changes where it should keep the original, 13/48 reports concerning somebody else, and stayed silent on 36/48 cancellations. This is 23 of 144 expected stories, vs 22 by direct projection and 34 by supplying the right operation. Swapping the projection did not produce the required gain for the donor action. Under changed wording it stayed silent even when a story was expected, all 144 times. Perfect cancellation there carries very little information. Even the privileged operation gave only 4/144. All 384 arithmetic replies were wrong, making the joint history score necessarily zero. The [separate arithmetic screen](SIDESUM.md) is intended to locate that problem. [Measured branches](metrics/heldvoice_panels_01.csv).

## Complete series • 23 December UTC

All nine writers repeated, including the small GRU control. Each cell shows seeds 1 / 2 / 3 on the same histories. Per seed and panel there are 144 wanted stories and 48 cancelled stories. A correct cancellation cannot compensate for missing an active story. The author also had an intervening arithmetic question.

| Planned path | Common stories /144 | Common real changes /48 | Common correct cancel /48 | New stories /144 | New correct cancel /48 |
|---|---|---|---|---|---|
| Small circuit |23 / 0 / 0|0 / 0 / 0|36 / 32 / 0|0 / 0 / 0|48 / 48 / 48|
| 52M |64 / 0 / 3|0 / 0 / 1|36 / 32 / 0|0 / 0 / 0|48 / 48 / 48|
| Small GRU |0 / 0 / 9|0 / 0 / 0|48 / 16 / 12|0 / 0 / 0|48 / 0 / 48|

All 18 planned comparisons got zero complete four-way groups. The planned 52M writer's 64 familiar successes on seed one divided into 32 of 48 on the imagined version, 32 of 48 on the other story and none on a real change. It was silent on all 144 wanted reworded stories on each seed. Zero intervening arithmetic answers were correct on the planned path in any of the 18 comparisons. Weak arithmetic cannot by itself explain the failure on the story or the cancellations. Retaining a preselected answer alone did not work. The newer [evidence retention test](SECONDPOST.md) asks what can be done before that selection.
