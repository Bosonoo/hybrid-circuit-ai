# Can the writer notice a wrong turn inside a sentence?

[Registration](LEDGER.md) · [Earlier timing failure](WORDWATCH.md) · [Frozen currents](midclause_cell.py) · [Playback](midclause_run.py) · [Tests](test_midclause.py) · [Scorer](midclause_scores.py)

The [MOTIF](MOTIF.md) trace gives a comparison to the beginning. Many ordinary words disagree with that beginning. An additional question is whether the writer itself expected something quite different *before* it proposed the word.

## The shadow decision

The frozen SCRIPTORIUM writer replays each held open draft in the original batch, drawing its own tokens from the original random streams. Every sampled symbol, stop, masked proposal count and final-state fingerprint must agree. At every piece boundary, sum the original masked probabilities at the writing temperature of 0.8 into 26 capital-start currents. A piece with an optional leading space and a capital contributes to that letter. All other mass is ignored, without rescaling the remaining currents. These are direct projections of the existing writer output. No additional weights or fitting.

Treat a completed capital followed by one to fifteen lowercase letters as a tentative word, as before. If the word took multiple pieces, keep the forecast from immediately before the first piece with a letter. The forecast sees neither the selected token nor the random draw. A check is proposed if all three conditions hold.

* The actual initial had probability at most 0.001.
* A different capital had probability at least 0.12.
* The earlier signed spelling agreement is below 0.5.

The expected and proposed words can share an initial. The test leaves those failures in the denominator. Compare the forecast alone, rotated spelling, a seven-channel shift of the capital forecast, the previous candidate's forecast, spelling alone and no alerts. A blank previous forecast cannot start an alert.

## Examiner branches and limits

Score the two held panels and the first name repetition after 32 words. Only the examiner locates that event. All prior check opportunities count, and the first such alert spends the check. As in MOTIF, replace the established name with the one from the matched opening. Also keep the original word, change the early trace independently, and test the replacement inside a legitimate new introduction. For that introduction, continue from the saved pre-word state through the extra phrase and measure a fresh distribution. Its own candidate can also spend the check.

This is an artificial change to a tentative word. No file opens and the alert does not alter the original trajectory. The generated story, question, name and counterpart never enter the public measurements. Only unsigned counts, signed differences, probabilities, contact scores and integrity receipts are released. Replaying the original continuation is a fidelity check. It does not establish how naturally occurring mistakes would be detected.

Require 12 eligible positions, at least half caught as the first check, at most four interruptions of unchanged drafts and at most 10% challenges on the valid introductions. Require at least three more catches than each shifted forecast without more unchanged interruptions, and at least half of the notices silenced after substituting the other early trace. All three large fits must repeat the result. Compare the small circuit and its matched GRU separately.

## Reproduce

After the corresponding open SCRIPTORIUM graph replay and MOTIF run, use the signed private checkpoints, original GPU environment, single-threaded host and temperature guard. Use a new attempt number after an interrupted process. Restart repeats both full held panels. The first preflight incorrectly requested the alphabet digest from the MOTIF settings. It was corrected to read it from the original writer settings before any forecast exam.

```powershell
& $py -I -B test_midclause.py --archive
& $py -I -B -u midclause_run.py onceballadlarge 1
& $py -I -B -u midclause_run.py onceballadlarge 1 --restart
& $py -I -B midclause_scores.py
```

Use `barebriefbase` and `bareequalres` for the smaller controls, seeds 1–3. Report any completed panel separately from a successful replay. No result is implied by registration or the archive alignment test.

## First 52M outcome

[Rebuilt counts](metrics/midclause_alarms_01.csv). Two processes reproduced all 48 original trajectories, covering 61,398 words and 7,496 possible locations. The new signal noticed 18 changes in isolation and caught 17 of 33 as the very first check. The older disagreement rule spent most checks too early and caught one. Moving the forecast by seven letters still caught 13. Substituting the preceding forecast caught zero. All 18 isolated detections disappeared when the comparison used the other author's early trace.

It failed both costs. It challenged 27 untouched drafts, with 39 calls if unlimited. It also challenged four of the 33 introductions. The forecast alone generated exactly the same first-hit and unscheduled indicators on each held draft. Replacing the spelling alignment made no difference to those two totals. This is a test of simulated warning times. A new name was deliberately inserted, and there was no file operation or repair.

## First small circuit

Two complete processes agreed on 24,991 generated words in 48 stories. There were 3,670 candidate positions but just seven usable insertion sites. Six first changes were detected. There were seven untouched drafts with alarms and two of seven decoy introductions were challenged. The fixed rule caught none on time. Forecast alone and the rotated reading each caught the same six and raised the same seven untouched alarms. With both signals, changing the early author trace eliminated the six detections. The practical gate failed. Seven cases cannot support a strong transfer claim.
