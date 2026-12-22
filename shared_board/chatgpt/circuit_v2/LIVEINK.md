# Does remembering its own typing protect a writer against a misleading file?

[Register](LEDGER.md) · [Original desk control](PAPERKEYR.md) · [Echo transition](liveink_cell.py) · [Paired experiment](liveink_run.py) · [Tests](test_liveink.py) · [Receipt audit](liveink_scores.py) · [Practice order](LIVEINKR.md)

## Result

No first run earned the proposed move to the hand. In the large writer's first set, keeping the early request and the next three complete words **reduced** the number of fully correct histories from 12 to 8 of 16. Merely hearing the owner before the change reduced the count to 6. Erasing the four spelling rows after the opening restored the 12, while the controller activity stayed intact.

|Writer and seed|Eligible of 16|With different valid twin|Complete cold|Request alone|Three words|Erased|Historical answer on switched file with three words|Opening checks, three words → erased|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|52M 1|12|8|12|6|8|12|0|16 → 16|
|Small 1|12|8|12|6|8|12|0|16 → 16|
|GRU 1|4|0|4|2|2|4|0|12 → 16|
|52M 2|8|0|6|2|4|6|0|16 → 16|

All four repeated independently. The two circuits on seed 1 share a reader. Their results do not give two independent estimates of its quality. The GRU met the two selective checking contrasts. It also had only one usable manuscript, so the strict exchange was unavailable. The overall exchange test earns zero even when earlier openings made it impossible.

The large first-seed direct answer was correct for 4 of 12 eligible original-name requests after three words, compared with none on cold starts. It looked anyway. On six eligible requests to state the current agreement after discussing a name, it could answer two directly. It declined to look on all six, while cold it had asked on all six. The shift in checking explains part of the loss. A reduced check rate itself earns no credit.

## Method and limits

The task reuses the writer's recorded own output. The bench reconstructs the bounded sensory update, so it measures the route and proposed spelling before movement. The two original requests each have two draws. Each resulting manuscript is paired with two suggested names, each discussed and separately confirmed. Score the historical choice, current agreement, most recent suggestion and visible file independently. Also check for unwanted spelling on quiet requests or acknowledgements. These are repeated conditions, never 16 new drafts.

A 67-value transient holds up to 64 applied printable character levels, the fill level and two word-boundary indicators. Collect only accepted opening output in the writing surface. Trigger once when the third word ends, the writer stops or the cap is reached. Reset the temporary buffer after this event. The earlier state keeps the four 232-value spelling rows and ordinary circuit or GRU voltages. The model sees no intended name, target, visit type or question class. Source identity, boundaries, printable coding, earlier calibration, the special initial writing phase and this window are supplied structure. The pilot explicitly checks invariance to chunking. Only physical replay can prove the timing of actual key echoes.

Controls include the earlier cold upgrade, hearing only the request, one or sixteen words, clearing or scaling after three, and exchanging values with the other draw without changing voltages. A file can be available, denied, blank or switched. Require agreement between the signed letter result and the independent spelling in predicted pieces through stop. The examiner can compare the other outcomes after the choice. Neither their labels nor the file are available to the choice. This is a small source discrimination task with a specialised display reader. It does not demonstrate spontaneous long-form composition or a live desktop.

## Repeat

Use the existing private V2 data root and original environment after the corresponding PAPERKEY probe and NEARLINE manuscript replay. Substitute each family and seed. These invocations leave earlier experimental records intact.

```powershell
& $py -I -B -u test_liveink.py
foreach ($stage in 'exam','repeat') {
    & $py -I -B -u liveink_run.py $h onceballadlarge 1 $stage
    if ($LASTEXITCODE) { throw 'liveink' }
}
& $py -I -B -u liveink_scores.py
```

All runs were on local synthetic data. Only numbers, settings and proofs are shared.
