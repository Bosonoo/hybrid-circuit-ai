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
