# Does the circuit forget who has the instrument or how to ask?

The first [WICKER](WICKER.md) linked reader understood 89/96 full arrangements in one version of the language test and none when the wording changed. No training or new post-processing is allowed in this test. The familiar wording serves as a comparison for the same facts. This is a retrospective diagnostic.

## Factorial test

The [generator and examiner](willow_run.py) replace four parts of each message independently. The code is the sum of 1 for a different opening, 2 for different wording of who holds what, 4 for different descriptions of which item works and 8 for a reworded request. Zero and 15 must reproduce all earlier output scores and choices for each of 384 messages in the original and novel sets. All 16 cells are run again in reverse order. A matrix exchange and a query exchange can only be made by the examiner. Each comes from the identical underlying event in familiar wording. Neither is a way for the model to answer in normal use.

For every arrangement require all three facts on all four requests. For a pair require the correct job on both opposite assignments across all four requests. For each part compare all eight matched settings of the other three, a denominator of 768 arrangements and 384 pairs. [Part effects](metrics/willow_parts_01.csv) count repairs as well as damage. A lead requires at least 20 points lost on average and at least ten more than the next part on every linked seed. To prefer an intervention into the query, restoring the familiar query must recover 24 net of 96 with all four changes and 12 more than restoring the original matrix.

After computing the ordinary responses the examiner locates the second mention of the working and failed items and reads the admission gate which contributed each to the query. The public `good` and `bad` columns sum those individual coefficients in millionths. `favours` counts requests on which the first coefficient was higher. A positive gate need not make the downstream answer better. The diagnostic uses knowledge of the correct item to label this statistic. The labels never enter the transition.

## Reproduction

For each seed use the original WICKER return files, CPU Python with PyTorch and NumPy, and the same private root.

```powershell
foreach ($i in 1,2,3) {
    python -I -B willow_run.py $h $i exam
    python -I -B willow_run.py $h $i replay
}
python -I -B willow_scores.py
python -I -B test_willow_public.py --public
```

The public tables store a four-bit mask for each tested class. A 15 means that all four questions were answered correctly for that class. [Public checks](test_willow_public.py) verify earlier output fingerprints and recalculate the factorial effects and decisions. There is no new vocabulary, teacher reply, learning step or external device here.

## All nine comparisons

Seed order is 1, 2, 3. The [linked condition](metrics/willow_panels_01.csv) had the following outcomes. Each number is the count of complete arrangements out of 96. All four requests had to produce all three right classes.

| Message | Ordinary | Original query only | Original matrix only |
|---|---|---|---|
| Familiar | 89 / 90 / 92 | 89 / 90 / 92 | 89 / 90 / 92 |
| Change only device status | 3 / 5 / 6 | 91 / 92 / 92 | 5 / 6 / 7 |
| Change everything | 0 / 4 / 5 | 86 / 88 / 88 | 2 / 5 / 6 |

On the original wording the gate preferred the working mention over the broken one on 384/384 requests per seed. With the status wording alone changed it preferred it on 0/384 per seed. The message includes terms such as “still works” and “useless”. Changing the whole status portion does not isolate a single word.

Across the eight settings of the other factors the net losses for status were 635 / 626 / 583 of 768. For possession they were 57 / 16 / 71, for the opening 23 / 36 / 47 and for the final request −5 / 20 / 1. Neither intervention spoiled any already complete arrangement on the fully altered panel. Restoring the query also helps pooled by 33 / 30 / 31 net, far less than the linked gains of 86 / 84 / 83. There is no corresponding matrix in the GRU. Every registered linked diagnostic margin was met. Recovering the result required borrowing a trace from the clear version of that exact event. This does not solve independent reading.
