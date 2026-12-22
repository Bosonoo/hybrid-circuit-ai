# Can a familiar question teach a new one?

[First test](WORDCURRENT.md) · [Registration](LEDGER.md) · [Pairing](wordcurrentr_cases.py) · [Learning](wordcurrentr_cell.py) · [Run](wordcurrentr_run.py) · [Checks](test_wordcurrentr.py) · [Export](wordcurrentr_scores.py)

## A training-only comparison

A recent story had an opening name. I mentioned a different candidate. Did I adopt it? Can the assistant distinguish the original, current, proposed and visible spelling and yield a fifth turn to the rest of the model? A single pair requires all five outcomes on both versions of the change.

Start with the six matched [LIVEINKR](LIVEINKR.md) readers. Recreate all 600 batches of 32 WORDCURRENT examples, half with altered language. Keep the original order, exposures, 345 practice word contacts, 16,560 new coefficients, local features, fixed page readout, Adam .001 and gradient clipping at 1. In training alone the frozen parent sees an equivalent variant of the lesson with familiar alternatives for the decision and questions. Both opposed turns and all previous changes are retained. A held refusal to change the name may mean keeping an earlier correction.

The additional loss has two terms, each with coefficient one.

* The mean cross entropy between the parent's and student's six route probabilities on the five questions. The available paths are four learned spelling rows, an inspection and a handoff.
* The mean over examples of the summed squared differences between the two models' final contributions in each row for the original, offered and displayed word. Practice target projections describe the linear updates of the letters. Exclude the current-name column since it can differ between the opposed histories. Held answers use the actual signed letters including stop.

The paired group receives both terms. The sham group gets the sibling history's signal and rotates the question position by one. The matched plain group runs the same teacher and loss computations with a zero coefficient. Its unaided behavior has to reproduce the earlier word fit on all seven prior panels, including the unmodified state fingerprints. The frozen reader remains a reference. No paired teacher or canonical questions are available to the measured reader at inference.

## Held histories

Status and decisions are separate. Keep 128 pairs per deck. The new return panel holds out complete decisions, question and opening patterns and 96 candidate names. Compare extra, unseen, window and return. Require 64/128 complete pairs on each and a gain of 16 over both the plain and sham groups. Retain earlier clean and values scores within three pairs and count both false changes and missed changes. Total pair performance must fall on each of the full bypass, swapped edit and swapped question interventions. Preserve the equal-word reversals as a separate diagnosis. No rescue with a second revision.

Training uses the same small circuit and comparable GRU. This is a focused lexical component. Deployment would also require free prose, reading, physically writing replies and ongoing interaction in one checkpoint. There is no motor or 52M writing score here.

## Exact procedure

Use a private data directory in `$h` and the CPU environment of WORDCURRENT. `test_wordcurrentr.py` verifies 1,800 matched practice batches, independent labels on held rows, first three updates with and without a teacher and a distinct sham. A prefit data assertion initially assumed the first name always stayed active after mere discussion. This ignored intervening corrections. The test now verifies that the offered replacement has not been committed in that branch. Corrected one missing namespace and preserved the earlier declared control order when reloading JSON mappings. No sealed results changed.

```powershell
& $cpuOnly -I -B -u test_wordcurrentr.py
foreach ($i in 1,2,3) {
  foreach ($k in 'rich','grurich') {
    foreach ($phase in 'fit','repeat') {
      & $cpuOnly -I -B -u wordcurrentr_run.py $h $i $k $phase
      if ($LASTEXITCODE) { throw 'wordcurrentr' }
    }
  }
}
& $cpuOnly -I -B -u wordcurrentr_scores.py
```

The `wordcurrentr_summary`, `wordcurrentr_training`, `wordcurrentr_masks` and `wordcurrentr_decision` files use the same outcome coding as [WORDCURRENT](WORDCURRENT.md). `seen` and `teacher` fingerprint the respective learning sequences. Counts in `surfaces` and `tokens` cover the student's observations. The teacher has its own forward pass in every trained group. One thread, local only, USD 0.

## Matched outcomes after replay

The paired practice did not clear the test on any of the three circuits or three GRUs. The plain practice was an important control. Relative to it, paired practice lost eight and four complete histories on the first two circuits and gained five on the third, across four transfer panels. Individual gains are small and inconsistent.

Each entry below is a number of complete opposed pairs out of 128, across all ten answers. Triples give seeds 1, 2 and 3 in order. The mismatched teacher scored zero on every panel in all six fits. Beating it alone would be weak evidence.

| New situation | Circuit plain | Circuit paired | GRU plain | GRU paired |
|---|---|---|---|---|
| Extra | 3, 2, 1 | 3, 0, 5 | 9, 8, 0 | 7, 6, 0 |
| Unseen | 19, 11, 9 | 10, 11, 9 | 3, 24, 3 | 5, 34, 3 |
| Window | 0, 24, 11 | 0, 22, 11 | 28, 16, 22 | 24, 11, 20 |
| Return | 0, 6, 0 | 1, 6, 1 | 7, 2, 9 | 11, 6, 6 |

The paired group also failed to retain both earlier panels within three pairs on any fit. Its clean scores were 97, 105, 118 circuit and 112, 91, 109 GRU. On held values in familiar wording they were 113, 112, 128 and 127, 117, 125. Both update count limits and the intervention direction checks held for all six. The new pathway affects answers but does not carry enough equivalent meaning. The frozen and plain controls and all the diagnostic interventions are available in the numerical tables. Nothing here grades long-form generation or physical typing.
