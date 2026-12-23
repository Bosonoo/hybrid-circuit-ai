# One private file to reproduce the complete marked keyboard policy

[Before testing](LEDGER.md) · [Numerical bundle](bookstand_cell.py) · [Verification](bookstand_run.py) · [Scoring](bookstand_scores.py)

The [LINOTYPER](LINOTYPER.md) actor used a number of earlier directories during construction. Here the author, accumulated contact weights, calibrated pixels, reader, motor coefficients, intermediate projections, piece vocabulary and legal mask live together. The new process receives one archive checked against the digest in its receipt. The receipt supplies no decision. Only ordinary arrays and alphabet metadata are read. There is no deserialisation of executable objects. The loader checks every array again after creating the live circuit. The inherited marker conventions, training labels, BPE tokenisation, piece mask, calibration, field opener and echo checks still matter. This bundles the earlier policy and preserves its wiring. It does not demonstrate joint training or independent understanding of a screen.

All weights, alphabet data, simulator artwork and live device state stay outside Git. The single archive holds a blank starting policy. It contains neither the world nor an unfinished conversation. A separate in-progress save is required to resume work. [The examiner](bookstand_run.py) alone opens simulator artwork. There is no OS input.

## Test

For both circuits and the small GRU comparison, use seeds 1–3. Compare

1. All registered coefficients and stored arrays by their content digests. Reject an incorrect expected digest.
2. All 24 original marked requests. Measure the full proposed drafts, first and last states and masked attempts with identical pixels. Check the first 96 simulator ticks of each, exact actions and end state. While replaying the pixels, change hidden expectations and outcomes in another simulator. Require identical decisions and state.
3. An entire first ordinary visit, from visible light to actual motion, pressure, characters and release. Verify the historic outputs separately when the matched earlier replay is complete. Keep historical parent mismatches visible.

Counts include the motor arrays loaded for the inherited hand, the 48 learned mixture entries and the fixed eye coefficients. These are not the number updated in one course. Total values also include metadata bytes, calibration examples, lookup tables, fixed buffers and masks. Completion of a typed draft says nothing about whether the story earned its ending.

## Reproduce

Use the environment, local data and parents in [LINOTYPER](LINOTYPER.md). For each `$a` in `barebriefbase`, `onceballadlarge` and `bareequalres` and `$i` in 1, 2, 3 run

```powershell
& $py -I -B -u bookstand_run.py $h $a $i build
& $py -I -B -u bookstand_run.py $h $a $i restore
& $py -I -B bookstand_scores.py
& $py -I -B test_bookstand_public.py --public
```

Opening `policy.npz` with `bookstand_cell.restore(path, expected_sha256)` needs only that private file, the expected digest and the source dependencies for the policy. The examiner additionally verifies the module set and reproducible results against receipts. Model global weights stay frozen.

## First package

Small RC seed 1, 5,690,233 counted coefficients, 24,511,763 bytes on disk. The standalone comparison matched all 24 original drafts, first 2,304 action ticks and the first complete trace of 9,963 ticks. That trace applied 417 typed characters, submitted, then stopped on absence of a live field (issue 2). No contact stayed down. All 24 also agreed with the archived trials. Restoration took 0.575 seconds inside the measuring process on this machine, excluding interpreter setup. [Measurements](metrics/bookstand_fits.csv) · [Per-visit evidence](metrics/bookstand_replay.csv).

## First large package

Large RC seed 1 restored from 213,524,593 bytes with 52,940,185 counted coefficients. It matched 24 ordinary drafts, 2,304 prefix ticks and one full trace of 7,089 ticks with 295 visible characters. Load here was 2.856 seconds, excluding interpreter setup. The same no-field stop followed submission. This verifies packaging and replay, not a successful conversation.

## More packages

Small seeds 2 and 3 and large seed 2 have standalone parity with the in-process implementation, 24 drafts and 2,304 prefix actions each. Full first traces covered 8,196, 6,537 and 7,368 ticks respectively. At this comparison cutoff the corresponding prior LINOTYPER archive was pending. The zero in the historical match column with archived = 0 means unavailable. Large seed 2 also has the inherited parent contact mismatch documented under [CUEBOOKR](CUEBOOKR.md).

## Both circuit sizes through seed 3

All six packages agreed with their corresponding local construction for 24 drafts and 2,304 prefix ticks per package. Large seed 3 completed 7,010 ticks in its separate full first trial. As on seed 2 the reader has a different origin from the historical comparison. Only the two seed-1 packages had separate historical receipts at this cutoff. Use [archived and matched_restore](metrics/bookstand_fits.csv) to distinguish the comparisons.

## Nine packages and 216 paired replays

Include the earlier equal-size recurrent comparison. All three restored GRU packages reproduced the original local construction on 24/24 drafts and 2,304/2,304 checked action ticks each. Their first full traces ran for 14,349 / 9,934 / 4,291 ticks and wrote 653 / 411 / 169 characters. At this recount all nine packages had independent reload agreement. Six packages, all seeds one and two, also had earlier archived receipts and agreed on 24 of 24 there. Seed-three comparisons against the additional prior archive were still pending. Large seeds two and three retain the different sensor provenance. These results qualify recovery for this fixture. They do not establish that the words were right or that stopping was safe.
