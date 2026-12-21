# What made it check?

Restore the saved pre-view state for each reached request in [INKWELL](INKWELL.md). Hold each twin's words, hand and prior submission trace fixed. Exchange only five statistics of its unspoken answer distribution with the other sample under that instruction. Check the original log and a sham exchange. The outcome is an inspection request. These comparisons do not supply the writer with a candidate name. They do not imply a subjective feeling.

The primary pairs are continuations where exactly one writer checked and exchanging distribution statistics reverses both decisions. Use the peak of the first prediction as a specific comparison. Entropy, gap, stop and other statistics can disagree. Compare observed outcomes with the same number of checks randomly assigned in the pair. Give the unseen opportunity a perfect answer to form a conservative bound. Require four switches, three quarters choosing the lower peak and two answers gained per seed. See [registration](LEDGER.md).

|First fit|Switches|Checked the lower peak|Lower bound in answers|Lost menu recovered without cursor|
|---|---:|---:|---:|---:|
|Small|3|0|−1|4/4|
|Small, new access trace|2|0|−0.5|2/2|
|Small GRU|5|5|−1.5|8/8|

No sham changed the decision. Retaining prior target evidence matched every lost menu in these three runs too. Removing the cursor and inspecting retained evidence are examiner controls. Neither branch can make a press. A negative bound alone does not prove that checking hurt.

```powershell
& $py -I -B test_revisit.py
& $py -I -B revisit.py $h barebriefbase 1 original
& $py -I -B revisit.py $h barebriefbase 1 effect
& $py -I -B revisit_scores.py
```

Use each actor and seed listed in INKWELL with the corresponding completed restarts. Stored states and simulator tapes stay private. `effect` uses INKWELLR.

## Full comparison on the frozen histories

[Individual choices](metrics/revisit_choices_01.csv) · [Pairing and bound](metrics/revisit_matches_01.csv) · [Cursor test](metrics/revisit_menu_01.csv) · [Totals](metrics/revisit_totals_01.csv)

For each cell below the numerator is the number of continuation switches in which the checker had a lower peak. The denominator is switches, not tasks. Zero of zero means no switch.

| Actor | Original seeds 1, 2, 3 | With submission trace | Original bound | Trace bound |
|---|---|---|---|---|
| Small | 0/3, 1/1, 0/0 | 0/2, 1/1, 0/0 | −1, −0.5, 0 | −0.5, −0.5, 0 |
| Small GRU | 5/5, 0/0, 1/4 | 6/7, 0/0, 1/3 | −1.5, 0, −2 | −1.5, 0, −1.5 |
| Large | 0/0, 2/2, 2/2 | 1/1, 3/3, 2/2 | 0, −0.5, −0.5 | −0.5, −1, −0.5 |

Among the few large switches, every check went with the lower peak. This exchanges five statistics together. It cannot tell how much the peak alone caused and there are only ten switches including repeated starts. No per-seed result met all marks. No sham moved a decision. Of 119 marker failures examined over the 18 runs, removing the cursor in a diagnostic frame recovered a target in 119. Holding previously seen covered light recovered that same target in all 119. These cases overlap. [SIGHTLINE](SIGHTLINE.md) tests how far the real hand gets from there.
