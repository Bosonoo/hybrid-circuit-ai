# Did the picture tell it who gave what to whom?

TABLEAU tests what a three-output hand can say about an event it has already seen. Five people have printed names. Two objects travel from one person to another and one stays put. After the screen goes white, ask any of five questions using printed words. A reply needs a click in the field, three letters and Send. Sometimes a letter press has no effect. The policy must notice that, correct it and release pressure. No host clicks and no direct typing.

## What would count as evidence?

A model could answer “who has it?” from the last picture. It could answer “who gave it?” from the first one. So make three films with the same objects, labels, shuffled keyboard and question screens. Swap two sources while holding the end frame fixed, then swap two destinations while holding the first frame fixed. Ask all five questions from each restored numerical state. A group is successful only if all 15 branches are successful. There are 12 such groups per condition, 120 distinct names in the complete set and 72 films reused across all fits. The 360 questions per fit are dependent observations.

The normal test uses new casts and assignments. The transfer test makes **both** shapes which only stayed still in practice move, and makes one of the two shapes which only moved stay put. The vocabulary, silhouettes and rendering family are familiar throughout. This test probes recombination, not the invention of a new name for a shape.

The [registration](LEDGER.md) fixes seeds 1–3 and at least 10/12 perfect groups in each condition for each seed, 171/180 correct typed answers, 178/180 faithful deliveries and clean execution. The implementation also requires 180 clean reports, stillness during the film, no missing or repeated exposure and no change during blank retention. The earlier text stream must yield identical internal activity and answers. Two more complete groups on average than a matched fit without a changing time current are required for a timing claim.

## What was supplied

* The [world](tableau_world.py) renders 800 by 450 RGB frames. [Only the actor](tableau_cell.py) gets the picture and its previous state. It produces horizontal motion, vertical motion and pressure. One simulated step is nominally 20 ms. The supervisor restores the pre-question state between alternative futures. There is no input to a live computer.
* Fixed stations, three-character names, a page colour, known bands, fixed font spacing, a detector of three identical pooled frames and a white-patch mask help the actor. It can learn from stable endpoints, without inferring a path through the middle. The stage, blank interval and question order are set by the test. The letters, controls and pressure routine inherit the KEYWAYR assumptions. The prior projection was explicitly taught glyphs. The test supplies no target name, category or answer as a device input. Reading uses the familiar fonts, shot types and spelling convention.
* [The inherited listener](parcel_route.py) previously practised written statements and three-letter answers. The circuit PD4 and the matched GRU GP4 have the same 64 by 96 mutable matrix, one row address formed by an eight-component object direction times an eight-component context direction, and four internal updates on each question. The matrix is part of this state. Fitting freezes the inherited coefficients. The first and last accepted pictures each write by a simultaneous bounded correction from all occupied positions. The values are local spelling currents of the visible person at each position.
* A new shared 576 to 64 to 9 map takes 24 by 24 brightness samples and learns eight address components and one gain. A 2 by 8 map uses an exposure current, initially zero and updated by 0.95 of its remaining gap to one. The matched tied fit clamps the input to zero throughout training and evaluation. Both have 37,529 new parameters. The gain and the order-dependent bank updates are present in both. The only new loss is cross-entropy for the three final letters. Repeated practice features are cached. Each seed uses the same 96,000 practice questions in all four arms. Adam, rate 0.003, batches of 64 and global gradient clipping at 1 for 1,500 updates. No labels on the frames or visual attention and no learned general-purpose language generation in this experiment.
* [Physical evaluation](tableau_run.py) includes 36 consecutive blank frames, all state round trips and a 640-tick limit, plus eight observed post-send ticks. Every first proposal, effect and release is replayed by the [independent scorer](tableau_scores.py). Endpoint repetition, removal of timing, erasure and exchange of the bank are direct diagnostics. They do not earn keyboard credit. The read-only diagnostic [TABLEAUSCOPE](tableau_scope.py) also supplies the correct or an intentionally wrong object direction and compares the same three events described in words. It never enters the trained policy.

## Reproduce

Use a private data directory with the HOLDPAGE role fits and the corresponding KEYWAYR lens, hands and atlas described in the earlier ledgers. Start each fit in a fresh output directory. The scorer uses the same local data convention as `report.py`.

```powershell
foreach ($i in 1,2,3) {
  foreach ($a in 'PD4','GP4') {
    & $py -I -B tableau_train.py $h $a $i
    & $py -I -B tableau_run.py $h $a $i
    & $py -I -B tableau_scope.py $h $a $i
    & $py -I -B tableau_train.py $h $a $i --tied
    & $py -I -B tableau_run.py $h $a $i --tied
  }
}
& $py -I -B tableau_scores.py
& $py -I -B tableau_scope.py
& $py -B -m unittest test_tableau
```

[Fit settings and hashes](metrics/tableau_fits.csv) · [Training](metrics/tableau_curve.csv) · [Movies](metrics/tableau_takes.csv) · [Interventions](metrics/tableau_tests.csv) · [Per group](metrics/tableau_groups.csv) · [Panels](metrics/tableau_panels.csv). An incomplete panel has no gate decision. There is no claim about a general desktop, reading an unseen font, real-time performance, or story writing from these trials.

## First reading at the twelfth snapshot

PD4 clock 1 delivered all 360 proposals cleanly. On familiar roles it got 147/180 answers and 7/12 whole groups. With the charge held at zero at readout replay the answer count fell to 92. Reversing familiar roles reduced the normal score to **0/180**, despite 180 correct deliveries. The prediction of at least eight familiar groups on every seed is already wrong. GP4 clock 1 got 180/180 and all 12 familiar groups. Its reversal table at this cutoff covers 11 groups and 77/165 correct answers. A [separate diagnosis](tableau_scope.py) and the registered revision are under way. Counts here are fixed at the first report. Further rows will be reported by seed.

## All first fits and the readout change

Per seed, columns separated by slashes. 180 answers and 12 groups per condition. A group requires all 15 answers.

| Reader | Familiar | Familiar groups | Reversed roles | Reversed groups |
|---|---|---|---|---|
| Circuit with exposure current |147/180/174|7/12/11|0/89/157|0/1/6|
| Circuit with tied exposures |87/108/105|0/0/0|0/65/80|0/0/0|
| GRU with exposure current |180/180/180|12/12/12|83/77/172|0/0/9|
| GRU with tied exposures |108/108/108|0/0/0|50/33/106|0/0/0|

Distinguishing the moments helps, especially with familiar assignments. Neither reader transfers reliably. Even the best clock GP4 seed misses one of the required ten reversed groups. Low seed variation was an unsafe assumption. [TABLEAUSCOPE](metrics/tableau_scope_panels.csv) tests one original film per question. The circuit gets 35/36/58 of 60 with a written version, 0/29/51 with the film and 31/47/50 supplying the correct object direction. GP4 gets 30/36/60, 27/25/57 and 36/31/53. Correcting just this part of the address leaves errors. This intervention uses privileged information and the same held panel for diagnosis.

**TABLEAUR** fits a new contact layer including a context correction and keeps the old reader for the earlier skill check. See [cell](tableaur_cell.py), [training](tableaur_train.py) and [scoring](tableaur_scores.py). Each fit uses 1,500 updates of 64. Free uses the task loss. Paired gives extra supervision matching the appearance and the written object name. Rotated supplies the same amount of supervision with the associations cycled. The three-letter response is composed freely within that fixed length. Roles are never reversed in practice. The marked question protects committed links. All variants share this help.

The first PD4 paired fit scores 131/180 on the original reversed roles, versus 74 for the new free reader and 0 originally. The fresh deck gives 136 versus 69 and zero perfect groups for either. The GP4 figures are 147 versus 91 on the original, 153 versus 84 on the fresh deck, with two versus one perfect fresh groups. **Both paired seed-one fits fail the new transfer gate.** The first save verification used mismatched gradient modes. [Repeating the comparison](tableaur_roundtrip.py) confirmed identical parameters and predictions in matching modes. The diagnostic across modes differed by at most 0.00000477 in logits with no changed answers. The first fit and [original training program](recipes/tableaur_train_e7e3eb4b7088e290.txt) remain recorded.

```powershell
foreach ($i in 1..3) {
  foreach ($a in 'PD4','GP4') {
    foreach ($k in 'free','paired','rotated') {
      & $py -I -B tableaur_train.py $h $a $i $k
      & $py -I -B tableaur_run.py $h $a $i $k
    }
  }
}
& $py -I -B tableaur_scores.py
& $py -B -m unittest test_tableaur
& $py -I -B tableau_reader.py $h moon clock free paired grupair
```

[Panels](metrics/tableaur_panels.csv) and [groups](metrics/tableaur_groups.csv) distinguish old from new. A partial group does not qualify. The optional [offline viewer](tableau_reader.py) reconstructs selected original-deck observations and actions in a fresh private file. [NICKNAME](NICKNAME.md) studies a separate explicit correction mechanism on the paired fits. It does not repair this score.

## Final controlled readout results

All 18 [revision fits](metrics/tableaur_fits.csv) and the 36 old and new [evaluations](metrics/tableaur_decisions.csv) finished. Each cell reports correct answers out of 180 on reversed visual roles in seed order. A group needs all 15 trials. The [group summaries](metrics/tableaur_groups.csv) aggregate 864 groups across both decks and both conditions.

| Treatment | Original roles reversed | Fresh roles reversed | Perfect fresh groups out of 12 |
|---|---|---|---|
| PD4, answers alone | 74, 88, 94 | 69, 72, 79 | 0, 0, 0 |
| PD4, correct pairs | 131, 180, 180 | 136, 180, 180 | 0, 12, 12 |
| PD4, rotated pairs | 89, 51, 67 | 92, 42, 58 | 0, 0, 0 |
| GP4, answers alone | 91, 47, 89 | 84, 36, 74 | 1, 0, 0 |
| GP4, correct pairs | 147, 136, 180 | 153, 123, 180 | 2, 0, 12 |
| GP4, rotated pairs | 84, 0, 48 | 80, 0, 44 | 0, 0, 0 |

Teaching which printed name went with which image improved perfect fresh groups by 8 per fit over either control for the circuit and 4.33 over answers alone and 4.67 over rotated for the GRU. Both beat the two-group prediction. The teaching signal supplies correct associations during training. Circuit seed 1 and GRU seeds 1 and 2 still missed promotion. Neither family qualifies. The predictions of at least one miss and no consistent circuit advantage were right.

All 12,960 simulated physical proposals were delivered faithfully across the two conditions, decks, model families and variants. Each of 6,480 deliberately dropped presses had a retry. There were zero wrong writes on these trials. The same motions and glyphs recur across models, so these are scored opportunities, with far fewer independent new scenes. The first failure on the fresh reversal task was choosing the person. [Panel breakdown](metrics/tableaur_panels.csv) and [teaching effect](metrics/tableaur_effects.csv).

A second [private replay builder](tableaur_reader.py) takes the independent deck and checks each action against the saved execution. Select the seed explicitly. It also shows wrong answers, displaced name lessons and the two GRU comparisons. The original viewer remains available.

```powershell
& $py -I -B tableaur_reader.py $h moon_new2 free rotated grufree grupair paired --seed 2
```
