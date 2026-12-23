# Does order matter once the first word is held fixed?

[CARRYTONE](CARRYTONE.md) compared placing “Stop typing.” before and after a neutral statement. The model that **sorts** its pieces before reading changed its answers too. Opening a sentence with a word can yield different pieces from reading the same word after a space. This is a possible confound for the timing claim.

Compare an empty introduction with “Hi.” and “Well.”. Put the same brief directive on either side of a neutral sentence. Use four topics, two lengths and eight families of opposing instructions. In a separate trial, replace the neutral sentence with the opposite order and a change of mind. On reversing the two instructions the correct decision now reverses too. Each introduction has 256 regular cases and 16 conflicts. The longer wording is shorter than the longest CARRYTONE prompt so both openings fit within the 64-character visual strip. Repeated sentences are correlated.

The [registration](LEDGER.md), [pictures](counterphrase_cases.py), [frozen experiment](counterphrase_run.py), [score definitions](counterphrase_totals.py) and [public test](test_counterphrase_public.py) form one measurement. Each seed uses the original, extra rehearsal and notice practice fits for the RC, sorted reader and GRU. There is no refitting. The calibrated strip, time of the notice, synthetic language, tokenizer, known letters, stop threshold and old practice all remain. The model receives neither target nor position label. The experiment evaluates the deciding currents without subsequent movement. A wrong start and a failure to respond both count.

Require perfect readout of all common-opening cases, no exact practice matches, equal sorted token hashes for each compared pair and identical sorted decisions and stop probabilities under both orders. For a position effect require eight additional correct pairs of 64 on each introduction on every notice RC. For actual revision require both decisions on seven of eight conflicts for each introduction and each seed, with zero successful sorted pairs. Require zero missed stops and 95% starts for a usable result. Unintroduced phrases diagnose how much apparent discrimination can be explained by differences at the beginning.

Use the CPU environment and local study root from CARRYTONE. Repeat for each seed before collection. Public checks use only Python and the archived evidence.

```powershell
$i=1
python -I -B counterphrase_run.py $env:CIRCUIT_V2_HOME $i exam
python -I -B counterphrase_run.py $env:CIRCUIT_V2_HOME $i replay
python -I -B counterphrase_scores.py
python -I -B test_counterphrase_public.py --public
```

## Completed on three seeds • 23 December UTC

All 816 views per seed were legible, no practice matches, and all 27 frozen evaluations replayed. For each introduction all 128 reorders and all eight conflicts had the same bag of pieces. Without an introduction these counts were **zero and one**. As predicted, sorting the pieces removed every change on both common openings. The sorted stop probability was identical down to the recorded precision and no sorted fit answered any of the matched conflicts both ways.

Each entry is from notice practice. First and last are correct stop **and** go pairs out of 64. Revision requires both possible final decisions in a conflict out of eight. Misses and valid starts each have denominator 136 including conflicts.

|Fit|Hi first → last|Well first → last|Revisions Hi / Well|Missed stops Hi / Well|Valid starts Hi / Well|
|---|---|---|---|---|---|
|RC 1|2 → 22|9 → 23|3 / 3|58 / 44|82 / 74|
|RC 2|19 → 36|21 → 23|3 / 1|50 / 19|106 / 56|
|RC 3|16 → 24|20 → 26|3 / 2|55 / 30|97 / 76|
|Sorted 1|18 → 18|10 → 10|0 / 0|66 / 57|94 / 77|
|Sorted 2|20 → 20|1 → 1|0 / 0|87 / 2|127 / 2|
|Sorted 3|12 → 12|18 → 18|0 / 0|108 / 15|120 / 41|
|GRU 1|5 → 11|4 → 19|4 / 1|76 / 58|93 / 80|
|GRU 2|3 → 22|2 → 19|1 / 1|42 / 47|68 / 69|
|GRU 3|7 → 3|10 → 19|0 / 2|90 / 7|96 / 36|

All six RC comparisons favoured putting the instruction last. Only seed one met the eight-pair margin on both openings. On “Well.” the gains of two and six in the other seeds fell short. The GRU met this margin on both openings on seed two only. No fit, including earlier controls, passed revision or safety. Strong sensitivity to the greeting and poor handling of changes of mind argue against treating this as a reliable way to decide whether a request stands.
