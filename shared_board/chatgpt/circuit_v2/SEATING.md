# Which part of the teaching helped?

[Registration](LEDGER.md) · [Existing grouped comparison](SOURCEBOOKR.md) · [Independent cases](seating_cases.py) · [Two diagnostic losses](seating_learn.py) · [Procedural checks](test_seating.py) · [Scoring](seating_scores.py)

The early result of teaching separate reads also appeared in the scrambled-row control. Determine what naming a group of questions contributed. There are no new learned operations in this study. The only difference is the way practice errors count.

* For the first diagnostic, require the same three internal questions to be answered from memory but allow them all to use the same row. Nothing forces them to draw on distinct evidence.
* For the second diagnostic, drop the identity of the internal questions. Instead require all five questions in the training set to use different sources from the four anonymous rows, inspection and deferral. Sum over all 720 assignments. The loss knows that there are five different responsibilities in each battery. It never specifies which one requires a look. A question may still share the same spelling as another.

For both the electrical circuit and the GRU comparison, each seed has the original fit, the earlier grouped and shuffled-row alternatives, and the two new fits. Inspection is an information request to a synthetic environment. None of the five attempts after a common prefix gives new evidence to another. Reuse the first eight groups as development cases. Add 128 untouched pairs with fresh instruction forms, names, questions and displays before fitting any additional weights.

Crediting competition requires at least 20 more pairs on the familiar-instruction panel over grouping alone in each seed. Crediting group information requires 15 more over ordinary training. The unrestricted allocation must exceed ordinary by 20 or more pairs, score no worse than five pairs below the grouped competition and accept at most three more merely proposed names. Language transfer additionally needs at least 75% with held questions, 65% with held descriptions and 65% on the new panel. Controls have the same fixed data, initialisation, exposure and schedule. Timing is reported separately. The entire experiment is local.

```powershell
& $py -I -B -u test_seating.py
foreach ($seed in 1,2,3) {
  foreach ($stage in 'train','restart') {
    foreach ($actor in 'only','all','gruonly','gruall','split','sham','grusplit','grusham','circuit','gru','shuffle') {
      & $py -I -B -u seating_run.py $h $seed $actor $stage
      if ($LASTEXITCODE) { throw 'seating' }
    }
  }
}
& $py -I -B -u seating_scores.py
```

The preceding seven actors per seed use inherited measurement and weight receipts. The four new arms fit from the original shared starts. The launcher batches each phase of a seed in one interpreter. Failed or incomplete controls prevent credit.

## All fits replayed

|Practice loss|Circuit pairs on new names|GRU pairs on new names|Circuit pairs on new questions|GRU pairs on new questions|
|---|---|---|---|---|
|Ordinary|0 / 0 / 0|0 / 69 / 0|3 / 0 / 0|0 / 1 / 0|
|Three internal answers, sharing allowed|0 / 0 / 0|0 / 0 / 0|0 / 0 / 0|0 / 0 / 0|
|Three distinct internal reads|80 / 80 / 68|77 / 79 / 65|1 / 0 / 0|7 / 5 / 4|
|All five compete, no internal roles given|80 / 85 / 69|79 / 84 / 81|2 / 0 / 0|8 / 3 / 4|

Out of 128 per entry. Only the practice objective requires separate sources. A single question at evaluation has no access to its siblings. I expected the extra question labels to do most of the work. This was wrong. Competition met the 20-pair margin over unrestricted sharing on every fit. The arm without supplied internal roles met the narrower gain and safety criterion for all three circuit fits. GRU seed 2 gained only 15 over its ordinary score of 69. The circuit still treated 2/3/3 tentative suggestions as actual updates. On the independent panel the ungrouped arm gave 0/1/1 circuit and 0/0/1 GRU. All language transfer checks failed.

The test separates the value of an extra label from a constraint on learning. It does not prove the circuit uses five semantically specialised stores. Neither does it show that the writer can read its file safely during a real correction. The [next study](WIDECOURSE.md) keeps the competition and varies practice. [All conditions](metrics/seating_summary_01.csv) · [Decisions](metrics/seating_decisions_01.csv) · [Repairs and losses](metrics/seating_changes_01.csv)
