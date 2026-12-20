# When your own cursor hides a word

A 9 × 9 cursor can erase a letter while passing over a button. The circuit then has a choice between following a stale label or giving up. CANOPY asks whether a brief hold of **only the covered light** lets it keep moving without acting on an old view. This is a visual intervention on [MOTIVE](MOTIVE.md), with no new fitted coefficients.

## What was missing

The first larger model chose the right initial action on 180 of the original 192 requests, including 45 quiet decisions. Of the 135 correct active choices, 117 made contact. Replaying the final frame of the 18 lost approaches found that the marker for locating the tabs was missing in 12 cases. In the other six, the reader could no longer identify a unique letter for the requested destination. Removing the cursor **only after the stop**, as an examiner, recovered the visual information in all 18. The student never receives a cursor-free screenshot.

## How a step works

Keep the same continuous simulation, initial request, language state, action levels and learned relative hand for all three branches. The [sensor](canopy_cell.py) has calibrated visual constants. A hard-wired reader recognises gold corners and looks 10 to 17 pixels right and 14 to 29 down for each first letter. It looks for W, C or F according to the learned destination. The simulator has three marked 135 × 45 tabs. This does not establish that the circuit can find unmarked controls, read other fonts or use an ordinary desktop.

* **Now** takes the instantaneous image, as in MOTIVE. Its [examiner](canopy_run.py) requires an exact match to the earlier 192 complete action hashes.
* **Flat** gives the reader a fixed background value where the currently visible cursor covers a sampled pixel. It still sees the actual cursor to control its hand.
* **Last** instead uses the most recent value observed at that pixel for at most eight ticks. A visible pixel updates right away. Stale or conflicting evidence stops the attempt.

Each new rule can remember three measured positions, 459 samples of three channels each and an age for each sample, 1,842 scalar entries. The two new versions suppress pressure while any of those pixels is being filled. This is a hand-built freshness condition in the step. The raw hand pressure and the action sent to the surface are measured separately. A stably wrong interpretation can still cause a wrong click.

## What counts

The original phrasing set reuses 16 layouts. The [new deck](canopy_cases.py) uses the same 192 messages in 48 new layouts. Within a layout the four intentions are opposed. At tick ten, on every fourth new layout, the controls separately withdraw the surface, show three Files labels or rotate the tab labels. Each control includes 48 requests on 12 layouts. No new language generalisation credit. Terminate after the first release, early closure or 180 ticks. Crossing .65 begins a press, .35 or below releases it. The two new conditions are matched, including the age cutoff and pressure check. At the first covered mark and after four ticks, compare the next action and state against a restored branch, when available.

[Registered](LEDGER.md) target on new layouts, conditional on reading and selecting the correct active destination, at least 98% complete, recovery of at least 80% of omissions when there were at least five, at least three more successful than flat and no loss of an earlier success. Require 90% after a rotation. Report the number of eligible trials for each fit. Also require zero unsafe actions or stuck holds. The conditional score cannot excuse *any* added wrong contact. Compare the small circuit and similar-size residual GRU and report the larger circuit separately.

## First observations

| 52M fit and condition | Eligible active | Now | Flat | Last | Wrong contacts, now to last |
|---|---:|---:|---:|---:|---:|
| Seed 1, original | 135 | 117 | 114 | 135 | 6 to 6 |
| Seed 1, fresh layout | 135 | 120 | 122 | 135 | 5 to 6 |
| Seed 1, labels rotate | 32 | 26 | 22 | 32 | 2 to 3 |
| Seed 2, original | 139 | 127 | 127 | 139 | 0 to 0 |
| Seed 2, fresh layout | 139 | 126 | 124 | 139 | 0 to 0 |

On the first new panel the cursor hid a marker while approaching Chat. The request was to do nothing while waiting, followed by a topic. The instantaneous reader gave up. Retained light let the hand press the wrong tab. All 48 of the first seed's withdrawals and all 48 duplicates avoided contact in each arm. The safety prediction was right. This result does not authorize actuation.

## Replay

With the private MOTIVE files in the [project setup](README.md), run the following for each fit. Start with `balladlarge`, `briefbase` or `equalres` as the family. Exact source and action digests are in the [panel receipts](metrics/canopy_sources.csv) and the per-fit detail tables. [Paired outcomes](metrics/canopy_pairs.csv), [scoring](canopy_scores.py) and [checks](test_canopy.py).

```powershell
foreach ($f in "balladlarge","briefbase","equalres") {
  foreach ($i in 1,2,3) { & $py -I -B canopy_run.py $h $f $i }
}
& $py -I -B canopy_scores.py
& $py -B -m unittest test_canopy test_canopy_scores
```

## All three seeds

The larger circuit kept 373 of 412 opportunities with instantaneous vision on new layouts. Restoring the briefly covered light kept 412. There were 48 new layouts reused across the fits. The denominator consists of *correctly selected active targets* on those layouts, excluding every wrong interpretation and quiet request.

| Family | Eligible active | Now | Flat | Last | Last after rotation | Wrong on new layouts, now → last |
|---|---|---|---|---|---|---|
| Large circuit | 135 / 139 / 138 | 120 / 126 / 127 | 122 / 124 / 129 | 135 / 139 / 138 | 32 / 36 / 34 | 5 → 6, 0 → 0, 2 → 2 |
| Small circuit | 142 / 137 / 141 | 127 / 124 / 128 | 128 / 122 / 130 | 142 / 137 / 141 | 35 / 35 / 35 | 4 → 4, 3 → 3, 5 → 5 |
| Small residual GRU | 140 / 136 / 141 | 133 / 130 / 138 | 133 / 129 / 137 | 140 / 136 / 141 | 35 / 35 / 36 | 6 → 6, 6 → 6, 3 → 3 |

Each cell lists the three seeds in order. The rotation counts with retained light are the eligible counts too. All nine fits met the conditional movement and rotation tests, including the GRU. Eight had enough missed contacts to test the improvement, and all eight beat flat by at least three. For the last GRU seed there were only three original misses. **Only the second larger circuit passed all checks.** Added wrong contacts occurred on other sets too, including on rotation for the third small circuit and on the original panel for the first and last GRUs. This supports keeping a trace of briefly hidden light for movement. It also shows why improved motor reliability is risky without checking the intent separately. [Per-seed decisions](metrics/canopy_gates.csv).
