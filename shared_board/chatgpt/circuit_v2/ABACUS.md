# Does the arithmetic transfer?

A small gain on an addition quiz after [extra practice](REFRAIN.md) could mean learning the question, learning the small table or learning to add. [The locked probe](abacus_cases.py) separates these explanations. See the V2ABACUS entry in [the register](LEDGER.md). There are 120 blocks and twelve tasks each. A changed word can mean give a different person's total, subtract, wait, or copy a number. Each answer starts fresh. The old and new models face identical cases. Cases in one block are dependent. There are 1,440 prompts with repeats. No movement, transcript, calculator or intermediate answer goes into the model. A fixed vocabulary mask restricts output to the keyboard alphabet. Give the first greedy reply at most 16 pieces. Exactness needs a stop. Normalisation of punctuation and white space and pair tests are in the probe.

Read [per-seed outcomes](metrics/abacus_panels.csv), [paired successes](metrics/abacus_pairs.csv), [effects](metrics/abacus_change.csv), [decision flags and hashes](metrics/abacus_decisions.csv) and [exposure counts](metrics/abacus_exposure.csv) together. Require at least 108 correct per task and at least 102 correct on both sides of each matched pair. BRIEF and EQUALRES compare the small circuit and residual GRU. The larger BALLAD study compares three forms of practice with its own parent. There is no size-matched GRU at 52M.

### What the first fit shows

| Model and practice | Familiar | Rephrased | 13–24 first | Both 31–99 | Choose first person | Give second operand |
|---|---:|---:|---:|---:|---:|---:|
| 5M circuit bare |115|23|0|0|3|0|
| Small residual GRU bare |93|7|1|0|3|0|
| 52M parent |22|29|11|0|5|0|
| 52M bare |120|60|2|0|16|1|
| 52M one read |120|65|3|0|15|0|
| 52M four reads |120|62|3|0|16|1|

All entries are out of 120 for seed 1. Practice repairs the familiar wording and worsens the next larger range in this large fit. Every fit here fails transfer. The first [practice audit](abacus_exposure.py) finds all 120 small ordered additions in the added practice streams. Unseen wording can still ask a practised sum. It checks recoverable course material, with no claim about all earlier pretraining. The first launch stopped before answers when recording the second operand. [The initial table](metrics/abacus_initial.csv) preserves that attempt. The repaired run uses `verified.json`. The conditions in progress have their own rows as they finish. No selecting among seeds.

From this directory, with the corresponding private base data and REFRAIN parents available, set `$h` to a private evidence root and `$py` to Python.

```powershell
& $py -I -B abacus_exposure.py $h
foreach ($i in 1..3) {
  foreach ($a in 'briefbase','equalres','balladlarge') {
    $m = @('before','bare')
    if ($a -eq 'balladlarge') { $m += @('once','four') }
    foreach ($k in $m) { & $py -I -B abacus_run.py $h $a $i $k }
  }
}
& $py -I -B abacus_scores.py
& $py -B -m unittest test_abacus
```
