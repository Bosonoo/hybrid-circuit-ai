# PINIONR • adjust the landing and the ordinary pressure together

[Registered after the first held failures](LEDGER.md) · [Earlier evidence](PINION.md) · [Electrical adjustment](pinionr_cell.py) · [Fit](pinionr_train.py) · [Both decks](pinionr_run.py)

Keep the same six-pixel cap and next-step release. Add a transient gated 16-unit adjustment on the press tick and when already down. The inputs are the visually measured displacement from the learned landing, the hand's proposed motion and pressure, and its observed down level. Two outputs can refine the movement, one can reduce pressure on ordinary release. All start at zero. The dedicated cancellation movement remains the same. The hand still proposes the approach and pressure onset. The added path has 275 fitted coefficients and no extra persistent memory. This study is entirely local with no paid work.

In a synthetic lesson the position error has two uniform integer components from −5 through 5 plus a continuous offset within half a pixel. Teach the missing component of the approach, and zero pressure when the key is down. Use 512 Adam updates, batches of 256 at 0.01, with aligned and shuffled practice. Compare the old four currents, either component alone, both, shuffled, and explicit examiner alignment. Initial zero path, first two gradient checks, NumPy comparison within 0.00001 and every refit in reversed evaluation order were required. The previous layout must give its original results with adjustment absent. The fresh test adds 1,024 scenes per seed. Each deck repeats each scene across six settings. Motion, extra pressure and emitted effects are separate.

## Outcome

Both the native hand and the small GRU with the full adjustment achieved 1,024/1,024 paired effects per combination of seed, deck and condition. In the **fresh deck**, 18,432/18,432 paired trials for each hand. The numerical alignment reference also got every pair. In the fresh RC comparison the earlier hand got 17,102 with 450 unwanted keys and 16 late normal releases. Movement refinement alone got 17,963 with 469 late normal releases. Pressure alone got 17,118 with 450 unwanted events. Shuffling the teaching pairs got 17,168 with 458 unwanted events. Across both layouts and families pressure alone passed eight of twelve nominal screens, so the prediction it would suffice on the primary comparison was too optimistic. The complete learned module did better than expected under stress. Full [panel counts](metrics/pinionr_panels_01.csv) and [decision table](metrics/pinionr_decision_01.csv) include the failed arms.

The stop choice is still **supplied**. The existing no-movement screen correctly fails, since a release involves travel. This result applies only to the simulated printable caps and cannot justify live text entry. [UNPRESS](UNPRESS.md) tests permission and movement together.

## Reproduction

Run after PINION with the same synthetic inputs, the previous motor weights and fit receipts. Repeat for all three seeds. The final command needs only the repository.

```powershell
& $py -I -B pinionr_run.py $h 1 sample
& $py -I -B pinionr_run.py $h 1 train
& $py -I -B pinionr_run.py $h 1 replay
& $py -I -B pinionr_scores.py
& $py -I -B test_pinionr_public.py --public
```
