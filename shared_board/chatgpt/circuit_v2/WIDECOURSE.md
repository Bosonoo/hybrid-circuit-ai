# Which practice transfers to a new conversation?

[Registration](LEDGER.md) · [Source selection](SEATING.md) · [Lessons](widecourse_cases.py) · [Learning](widecourse_learn.py) · [Trial](widecourse_run.py) · [Fixture](test_widecourse.py) · [Export](widecourse_scores.py)

The small cell could learn several sources of evidence at once. On the same events, a new question could leave its answer inaccessible. This study changes what the circuit practises. It has no additional trainable parameters.

## Four matched courses

|Course|Names|Wording|
|---|---|---|
|all|Earlier set of 24|Original|
|names|480 new generated names|Original|
|frames|Earlier set of 24|Expanded|
|rich|480 new generated names|Expanded|

Use SEATING's six-way competition among 720 assignments during teaching. Any five of the four internal rows, inspection and deferral can be used together. At exam time each question runs alone on a copy of the event state. The model cannot consult another answer. Every added arm starts at the same seed and same weights as the earlier reference for that family. The run retains the existing source schedule, batch of 32, 1,200 updates with Adam at 0.003 and gradient norm cap of one. All requests and events have at most 16 word contacts. We report actual word counts separately. Each normalisation and operating rule stays fixed.

One independent random stream substitutes names consistently within each history. The second factor varies sentence forms, correction wording and questions. Three in four update and question lines are redrawn in expectation. Half of the initial and display lines change. Variations do not supply a role to the reader. The only inputs are the previous study's hand-built lexical currents, signed spelling values, and whether a line is authored or incoming. The simulator answers a request to inspect with the actual displayed word surface. It offers no direct file contents to a circuit that declines inspection. The control families share this machinery. Neither moves a mouse in this study.

## Assessment

New names on the original wording and all other prior panels are development comparisons. The additional mix panel withholds one fifth of the combinations of prefix, clause and ending. The far panel changes the patterns themselves. Each has a distinct reserve of 96 generated names. No exact question on these panels, the previous transfer sets or the TIMECOPY and JOINLINE requests may occur as a practice question after stripping punctuation and case. The fixture checks the construction before fitting.

An entire pair requires all five answers on both a proposed and a real change. There are 128 pairs in each panel. Report the opening name, adopted name, most recent offer, visible name and correct deferral separately. Also deny or exchange the paper, erase the internal values and exchange them between opposite histories. Condition changes are interventions for the examiner.

Require 96 pairs on the original held questions, 84 each on held descriptions and both new panels, and no more than four lost pairs on the original wording. On each new panel require at least 90% correct separately on confirmed and merely hypothetical changes, and 90% transfer to a changed display. At most 2% non-display inspections and 2% diversions of unrelated questions. A consistent factor effect needs 15 extra pairs in each matched comparison on all three seeds. Judge vocabulary changes on values and question variation on ask. Count lost and repaired examples together. The fixed GRU is comparable in size to this small circuit only.

```powershell
& $py -I -B -u test_widecourse.py
foreach ($seed in 1,2,3) {
    foreach ($phase in 'train','restart') {
        foreach ($arm in 'rich','names','frames','grurich','grunames','gruframes','all','gruall') {
            & $cpuOnly -I -B -u widecourse_run.py $h $seed $arm $phase
            if ($LASTEXITCODE) { throw 'widecourse' }
        }
    }
}
& $cpuOnly -I -B -u widecourse_scores.py
```

The case consistency fixture imports the existing tokenizer. Actual training and restart use the CPU environment of SEATING. The launcher batches consecutive actors of one seed and phase in a single process. The two reference fits use the previously restored weights. All new weights stay in the private data directory. Local cost zero.

## Three independent fits, all conditions replayed

Each entry gives the number of paired histories with all ten responses right, out of 128, for seeds 1/2/3. The same histories recur across fits. “Mixed” changes wording combinations and names. “Far” brings in different descriptions and questions. The TIMECOPY column uses its sentences in a short word test. There is no hand in this table.

|Controller and practice|New names|New questions|Both|After delay|TIMECOPY|Mixed|Far|
|---|---|---|---|---|---|---|---|
|Circuit original|80/85/69|2/0/0|1/0/0|0/0/0|4/9/16|0/0/0|0/0/0|
|Names|111/109/93|5/2/7|1/0/1|0/0/0|3/23/9|0/0/1|0/0/0|
|Wording|70/66/69|8/18/14|3/5/4|0/0/0|18/37/80|61/58/51|0/0/0|
|Both|114/111/109|16/86/28|14/30/12|0/0/0|51/20/49|89/88/88|0/1/0|
|GRU original|79/84/81|8/3/4|0/0/0|0/0/0|2/36/3|0/0/0|0/0/0|
|Names|122/105/94|13/5/3|2/0/2|0/0/0|34/49/5|0/0/1|0/0/0|
|Wording|66/71/74|41/26/12|7/4/4|0/0/0|8/14/38|55/64/56|1/0/0|
|Both|113/100/112|25/39/50|18/12/24|0/0/0|23/19/27|89/89/89|5/0/0|

The name change exceeded the 15-pair improvement on both circuit comparisons in each seed. One GRU comparison gained 13. Wording gains varied widely. Even the best repeated combination result left about three in ten histories incomplete, and each family failed every delayed pair. Adding many names together with many wordings was insufficient for understanding an unfamiliar description. The retained result is a controlled spelling curriculum. See [the full panel scores](metrics/widecourse_summary_01.csv), including access, refusal and interference checks, and [PAGECALL](PAGECALL.md) for a direct intervention on those states.
