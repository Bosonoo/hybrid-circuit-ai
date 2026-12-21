# BEARINGS • how far could asking the other way help?

Use only the published answers in [VIOLIN](VIOLIN.md) and [PORTAGE](PORTAGE.md). This is a retrospective limit on choosing between two existing question forms. The first ordinary large writer's error was known at registration. Keep each telling, writer, training condition, seed and world separate. Results of the two tellings are dependent. Every question starts from the same recorded batch state within a telling and a world. The code checks that state's fingerprint before comparing responses. Check the verified column before interpreting provisional fits.

* `direct` and `alternate` are the free answers from the two actual attempts. A gain means that only the alternate succeeded. A loss means the first succeeded and the alternate failed.
* `either` lets an examiner choose a wording after seeing the correct answer. This is an upper bound for using the two recorded attempts only. `both` requires correct answers on both versions. An examiner cannot supply or change any event.
* `timeline` requires the first mention and both chronological placements. `effects` requires actual and expected locations, the red case's destination and the alternative destination. `separate` requires the two location answers together when they differ. Exactly 16 of the 64 histories have this property. `shared` counts the histories passing on both tellings.
* In 16 stories the violin finishes inside red. When both current case and red destination were answered correctly count a missing actual location in `red_missing`. Require also the first colour and the hypothetical destination of the first case to use `routes_missing`. These are answers on separate branches. They can reveal inconsistency but cannot prove that the writer used either clue.
* `changes` compares the 32 pairs along each world axis. `disturbed` counts changed answers when the expected answer was invariant. Inspect the corresponding right and stable-right counts. A constant answer can also look stable.

Replay with Python 3.11 or later from the project directory. No models or private files are needed. Use `--build` to refresh the five output tables after adding new source rows.

```powershell
& $py -I -B test_bearings.py
& $py -I -B bearings.py
```

In the first ordinary large fit, the second case switched from 0 to 64 correct on both tellings. The first actual case on the main telling simultaneously fell from 41 to zero. On that telling changing every question recovered 90 answers but lost 111. A perfect examiner would recover the 90 alone. Even then 371 out of 512 gave only 5 complete out of 64 and no correct distinction out of the 16 different beliefs. On the other telling that upper bound gave 413 answers and 9 complete histories. No history would be complete on both tellings. The [48 per panel requirement](VIOLIN.md) remains. This result argues for testing the behavioral consequences of a story in addition to how the question is understood.

[Analysis](bearings.py) · [Checks](test_bearings.py) · [Limits](metrics/bearings_limits.csv) · [Components](metrics/bearings_scores.csv) · [Questions](metrics/bearings_queries.csv) · [World changes](metrics/bearings_changes.csv) · [Both tellings](metrics/bearings_shared.csv)
