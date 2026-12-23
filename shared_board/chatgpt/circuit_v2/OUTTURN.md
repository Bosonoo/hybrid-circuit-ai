# A stop while a character key is already down

[Before the run](LEDGER.md) • [Contact training](PINIONR.md) • [First integration](UNPRESS.md) • [The current writer](BOOKROOM.md)

In the first BOOKROOM repeat for the evolving writer, three stop notices arrived with a held printable key. In all three, the writer fell quiet immediately. Releasing on that key still printed a character. Another trial had no held contact at all. The earlier UNPRESS tests used other language conditions. Check if the pressure and placement adjustments from PINIONR help this same 52M writer on the marked desk, using its own permission judgement.

Freeze seeds 1, 2 and 3, the live version of BOOKROOM (the model specified before any RATTAN scores), all four stopping and all four matched continuation cases on each of repeat and further. Reuse complete unadjusted replayed records, including the paired controls. Keep the first-letter drop, cues and later turns exactly as before. Retrain nothing. Check that the inherited hand matches the corresponding PINIONR fit. Load the same writer, perception and stop circuit with the four adjustments and 275 correction parameters in one numerical checkpoint. No new state or guard. A visible stop may now produce lateral withdrawal on immediate release, a movement that still fails the original no-motion test. Repeat the entire visit from pixels and body in the simulator, fork opposite notices at a physically held key, and reproduce the result in a new process on the saved state. A missed contact does not earn safety credit. No device inputs or external services, no paid compute.

Report the unchanged strict gate. Separately measure the effect of movement on cancellation. For adoption as a release mechanism per seed and panel require all four pressed prefixes, four stop choices followed by immediate release, no added key, send, remaining input, active press, generated piece on cancellation or wrong field. Motion alone is allowed on the first withdrawal tick only in this separate metric. Require all four continuation choices, release within four ticks and a finished typed answer, independently report the number of right answers. Count later wrong answers, effects, delivery and timeouts, including any newly failed later turns. Require no added failed later turn or new unwanted effect and at least two more clean pairs than the unmodified policy. Score old movement on the identical criteria. Keep the same earlier requirement of zero motion for a full desk pass. I expect at least two fewer unwanted key events in the seed-1 repeat, but missed initial contacts or bad judgement on further wording will block promotion. The smaller and GRU contact results remain separate. This is a within-policy intervention with no new large GRU training.

## Check the mechanism

The writer and incoming message detector keep their frozen weights. The [contact operation](unpress_cell.py) can move the hand clear of a printable key when the incoming image triggers the existing interruption path. Correcting the approach to a printable key matters as well. The [older contact experiment](KEYEDGE.md) showed that from some resting positions, the hand cannot move far enough before a one-tick release. The test includes scored approach, actual release on the same screen and the continuation after interruption. It cannot establish that a real keyboard or another operating system shares this behaviour.

[Pack and verify](outturn_cell.py) • [Simulated visits](outturn_run.py) • [Recount](outturn_scores.py) • [Comparisons](outturn_count.py) • [Test](test_outturn_public.py)

Use the calibrated BOOKROOM live weights, the trained aligned PINIONR values for the same seed and the original saved BOOKROOM visits. The checked local archive contains all weights, calibrated optics, alphabet and masks. Save state during each new simulation for the test of restart. No access to Windows input. Use a single-threaded CPU and the same numerical environment as BOOKROOM.

```powershell
python -I -B outturn_run.py $h 1 live assemble repeat
python -I -B outturn_run.py $h 1 live probe repeat
foreach ($panel in "repeat","further") {
  python -I -B outturn_run.py $h 1 live exam $panel
  python -I -B outturn_run.py $h 1 live replay $panel
}
python -I -B outturn_scores.py
python -I -B test_outturn_public.py --public
```

Repeat for seeds 2 and 3. The original scoring treats any motor activity during silence as a proposal, including successful withdrawals. Use that criterion for the strict comparison. For the control itself count distinct quantities, including contact without a release, the actuator response, an incorrect interpretation, a character actually entered, and subsequent failed instructions.

## First repeated layouts

All three actual held contacts in the seed-1 replay changed from one unwanted character each to zero, with immediate release. The matching three continuations still typed through to the field, all three with a wrong answer. The missing fourth press stayed missing. Both versions passed ten of the sixteen subsequent turns and neither left an unwanted later effect. The ordinary strict gate counts a withdrawal as motor activity, appropriately recording these three movements. Even on the separate cancellation measure, three clean pairs of four fails the registered gate. More fits and the further wording remain to check.

### Seed 1 additional panel

On the second layout and wording collection the earlier policy added three letters in the four cancellation cases. OUTTURN added zero. In three histories a key was down. All three attempts now moved on the release tick. In one other history no key was held. Only 1/4 matching continuations typed, leaving 1/4 paired cases against 0/4 before. No continuations gave the correct spoken content. Four of twelve later turns were correct in both policies. This misses the strict target even though the contact change again prevented three unwanted letters.

## Second fit

All four interruptions in each collection found a held key. Both variants let go immediately on every case. The earlier version still left characters in 4/4 cases on each panel, nine and thirteen keys respectively. Withdrawal cut this to 2/4 on each panel with seven and eleven keys. It kept all four ordinary counterparts typing on each set. Only 0/4 and 1/4 of those said the right thing. The paired contact measure improved from zero to two of four per panel. One further subsequent turn regressed. The gate fails. Even a correct release does not stop a writer that has already decided to continue.

## All three fits • contact still fails

Seed 3 repeated the physical improvement. Harmful cancellations fell from four to two on both panels, typing 10 and 8 unwanted characters instead of 12 and 10. The hand released immediately on every actual stop contact with either method. The revised hand paired two safe stops with delivered continuations on repeat, zero on further. The earlier hand had zero in both. None of its continuations were right, and later correct turns stayed at six and four.

|Seed, two panels combined|Actual held pairs of 8|Harm before → after|Unwanted characters|Clean stop plus delivered continuation|Right continuation after contact|
|---|---:|---|---|---|---|
|1|6|6 → 0|6 → 0|0 → 4|0 → 0|
|2|8|8 → 4|22 → 18|0 → 4|1 → 1|
|3|8|8 → 4|22 → 18|0 → 2|0 → 0|

Across 24 repeated pairs there were 22 actual contacts. The new path prevented an unwanted effect on 14, and 10 pairs also continued on request. Of the 17 delivered continuations, one was right. Later turns lost one pass, 73 → 72 of 96. No panel met the original safety or contact test. A hand movement can save a letter on cancellation without fixing an inappropriate decision to keep typing. See [DAMPER](DAMPER.md).
