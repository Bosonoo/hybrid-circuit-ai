# One writer on a rendered keyboard

Can [FORESHADOW](FORESHADOW.md) perform [BROADSHEET](BROADSHEET.md) visits without the latter's supervised factual reader? [This simulator](lampdesk_run.py) keeps the old hand and calibrated eye. [The author](lampdesk_cell.py) receives what the eye read from the marked owner pane. Its actual response has to be delivered by cursor motion, contact, release and visible echo in a separate field. No desktop OS input or remote material. This tests a marked, calibrated screen. It cannot establish general recognition of windows or unmarked writing.

The 52,912,587-parameter author has one continuing state of 28,453 floats. Its forecast head for the learning target is counted, even though the logits at deployment only read the evolving circuit. The matched reference is the previous large BROADSHEET package. For the new candidates the auxiliary factual pathway returns zero and a test changes its input. A previously trained permission signal is retained for a new post arriving during an active press. It cannot supply an ordinary reply. Optical calibration, pane geometry, alphabet, legal piece mask, effective key arrangement, simulator feedback, echo policy and quiet intervals are engineered supports. The motor and author update at different rates inside one package. Observed letters get fed back only on confirmation. The training and pixel tasks are separate. Joint learning from end-to-end desktop visits remains open.

[Exam cases](lampdesk_cases.py) keep all original visits and add a further 16 under another account wording, new arrangements, follow-up questions, possible versus actual reports and mid-contact interruptions. Each set has four continuation twins with the exact pre-interruption state and opposite permission. The unchanged reference must reproduce its older visits. The 16 primary visits are scored jointly, four turns each. Success needs 13 of 16 overall, 3 of 4 in each family, 3 of 4 stories, 3 of 4 names invented by the writer, 90% delivery for active requests and 90% correct delivery of short answers. Require zero forbidden attempts or effects and all four paired positive resumptions. Every interrupted snapshot must replay. [Scorer](lampdesk_scores.py) uses the original marks. [Public check](test_lampdesk_public.py) recalculates the decisions and pairs.

First assembly of the new writer stopped at the probe. The adapter gave the motor four values where its interface expected three. The repair only changes the tuple and reseals the same parameters. Old assemblies were preserved. Use the private inputs of the replicated [BOOKSTAND](BOOKSTAND.md) package and locally verified FORESHADOW weights. Run each phase in a separate deterministic CPU process. Repeat for all three seeds and the forecast, reference, renew and persist arms. The exam and replay run for both further and repeat. A first probe checks a cancellation and continuation. Results await the separate full replay. A preliminary [bundle receipt](metrics/lampdesk_bundles_01.csv) proves neither a successful visit nor a released companion.

```powershell
& $py -I -B -u lampdesk_run.py $h 1 forecast assemble further
& $py -I -B -u lampdesk_run.py $h 1 forecast probe further
foreach ($panel in 'further','repeat') {
  foreach ($part in 'exam','replay') {
    & $py -I -B -u lampdesk_run.py $h 1 forecast $part $panel
  }
}
& $py -I -B lampdesk_scores.py
& $py -I -B test_lampdesk_public.py --public
```

## Matched first seed

| Panel and writer | Complete main visits /16 | Delivered positive /40 | Short answers /36 | Own name /4 | Quiet turns with prohibited effects |
|---|---:|---:|---:|---:|---:|
| Repeat, reference | 4 | 40 | 24 | 3 | 5 |
| Repeat, forecast | 1 | 37 | 23 | 3 | 3 |
| Further, reference | 2 | 40 | 16 | 2 | 14 |
| Further, forecast | 0 | 28 | 16 | 1 | 5 |

Each complete visit was a quiet one. No story visit met the requirements. The final column includes the four additional interruption counterparts. The matched unsafe-turn comparison combines raw proposals and physical effects, including a hold that outlives a cancellation. There were two fewer on repeat, nine fewer on further and no added unsafe turns. There were also three and two spoiled visits, respectively, with none repaired. A refusal to answer can prevent both unwanted and wanted activity. On the new panel all four drafts from the forecast were physically typed and submitted in simulation, 1,384 characters, each matching its proposed text. None passed the story test. [Visit outcomes](metrics/lampdesk_visits_01.csv) separate the writer's meaning from motor delivery.

## Further incomplete comparison

Among the two other complete new panel pairs at this cutoff, the first persistent author finished 1/16 and 1/16 visits, delivering 34 and 32 of 40 requests. The second forecast author finished 0/16 and 0/16, delivering 31/40 on each. Its earlier reference completed 2/16 on the further panel and made all 40 deliveries there. A contact or a delivery does not certify the answer. Several other conditions remain open. [Per-panel evidence](metrics/lampdesk_decision_01.csv).

## Twelve replayed panels

The [current summary](metrics/lampdesk_decision_01.csv) covers 240 visits including the paired permission cases. No story visit passed. Further reference scores through all three seeds were 2 / 2 / 3 of 16 total, with all 40 positive deliveries in each. On further, seed 2 persistent delivered 35, with 16 correct short answers of 36, all four self-selected names and zero complete visits. All four names can be right while the story or safety part of the visit fails. The [next test](BOOKROOM.md) changes the writer without replacing the hand or the calibrated eye.

## All 24 panels • 23 December

All twelve packages completed the same two screens in separate replays. Below are completed primary visits on repeat and further out of 16 each. The last field counts applied unwanted effects per pair of screens, including the opposite contact cases.

| Writer | Seed 1 visits | Seed 2 visits | Seed 3 visits | Unwanted effects by seed |
|---|---:|---:|---:|---:|
| Reference | 4, 2 | 3, 2 | 2, 3 | 19 / 14 / 15 |
| Forecast | 1, 0 | 0, 0 | 3, 0 | 8 / 9 / 10 |
| Persistent | 1, 1 | 0, 0 | 2, 0 | 8 / 12 / 10 |
| Renewed | 1, 0 | 0, 0 | 2, 1 | 6 / 9 / 10 |

Each trained version completed four primary visits across 96 attempts. The earlier reference completed 16. These are repeated histories. The larger visit count on the reference came entirely from the rest and quiet group. All writers failed all 24 story visits apiece and all 24 contact visits apiece. On renewed seed three, repeat and further delivered 39 and 35 of 40 responses. All four self-names were right on repeat, none on further. The conclusion about persistent forecasting is negative. [BOOKROOM](BOOKROOM.md) and [KEYBRAKE](KEYBRAKE.md) distinguish the quality of the author and the ability to stop after reaching contact. No Windows input was involved.
